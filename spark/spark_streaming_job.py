from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, udf, to_timestamp
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
import logging
import joblib
import pandas as pd
import os

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_spark_session():
    return SparkSession.builder \
        .appName("StockPricePrediction") \
        .config("spark.sql.streaming.checkpointLocation", "checkpoints") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0") \
        .getOrCreate()

def load_model(model_path):
    try:
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

def make_udf(model):
    def predict_udf(open_v, high_v, low_v, close_v, volume_v):
        try:
            # Skip if close is None
            if close_v is None:
                return None

            # Build features expected by the model
            features_df = pd.DataFrame([{
                "close_1": close_v,
                "close_2": close_v,
                "ret_1": 0.0
            }])

            prediction = float(model.predict(features_df)[0])
            return prediction

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return close_v  # fallback
    return udf(predict_udf, DoubleType())


def main():
    try:
        # Initialize Spark session
        spark = create_spark_session()
        spark.sparkContext.setLogLevel("INFO")  # Set to INFO to see more details
        
        # Load the model
        model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
        model = load_model(model_path)
        
        # Define schema for incoming Kafka messages
        schema = StructType([
            StructField("symbol", StringType()),
            StructField("timestamp", StringType()),
            StructField("open", DoubleType()),
            StructField("high", DoubleType()),
            StructField("low", DoubleType()),
            StructField("close", DoubleType()),
            StructField("volume", DoubleType())
        ])
        
        logger.info("Reading from Kafka...")
        
        # Read from Kafka
        df = spark.readStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", "localhost:29092") \
            .option("subscribe", "stock-ticks") \
            .option("startingOffsets", "earliest") \
            .option("failOnDataLoss", "false") \
            .load()
        
        # Debug: Print raw Kafka messages
        logger.info("Raw Kafka messages:")
        # raw_query = df.selectExpr("CAST(key AS STRING)", "CAST(value AS STRING)") \
        #     .writeStream \
        #     .outputMode("append") \
        #     .format("console") \
        #     .option("truncate", "false") \
        #     .start()
        
        # Parse JSON and add timestamp
        parsed_df = df.select(
            from_json(col("value").cast("string"), schema).alias("data")
        ).select("data.*").withColumn(
            "event_time", to_timestamp(col("timestamp"))
        ).drop("timestamp")
        
        # Add prediction
        prediction_udf = make_udf(model)
        result_df = parsed_df.withColumn(
            "predicted_price",
            prediction_udf(
                col("open"),
                col("high"),
                col("low"),
                col("close"),
                col("volume")
            )
        )
        # 🔥 Rename columns so Streamlit understands them
        result_df = result_df.withColumnRenamed("event_time", "timestamp") \
                             .withColumnRenamed("predicted_price", "predicted_close")
        result_df = result_df.coalesce(1)

        
        # Write to console for debugging
        console_query = result_df.writeStream \
            .outputMode("append") \
            .format("console") \
            .option("truncate", "false") \
            .start()
        
        # Write to CSV for persistence
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictions_raw")
        os.makedirs(output_path, exist_ok=True)

        file_query = result_df.writeStream \
            .format("csv") \
            .option("path", output_path) \
            .option("header", "true") \
            .option("checkpointLocation", "checkpoints/predictions") \
            .outputMode("append") \
            .trigger(processingTime="5 seconds") \
            .start()

        
        logger.info("Streaming queries started")
        
        
                # ---------------------------------------
        # 🔥 Merge part files → merged.csv + cleanup old files
        import threading
        import time
        import shutil

        merged_csv = os.path.join(output_path, "merged.csv")

        def merge_latest_files():
            while True:
                try:
                    # 1️⃣ Read all prediction CSV files
                    files = [f for f in os.listdir(output_path) if f.startswith("part-") and f.endswith(".csv")]
                    if not files:
                        time.sleep(10)
                        continue
                    df_all = spark.read.csv(output_path, header=True, inferSchema=True)

                    cols = ["timestamp", "symbol", "open", "high", "low", "close", "volume", "predicted_close"]
                    df_all = df_all.select([c for c in cols if c in df_all.columns])
                    df_all.orderBy("timestamp").write.csv(output_path + "/tmp", header=True, mode="overwrite")

                    # 2️⃣ Move the single tmp csv to merged.csv
                    for f in os.listdir(output_path + "/tmp"):
                        if f.endswith(".csv"):
                            os.replace(os.path.join(output_path, "tmp", f), merged_csv)

                    shutil.rmtree(os.path.join(output_path, "tmp"), ignore_errors=True)

                    # 3️⃣ 🧹 Cleanup → delete EVERY other file except merged.csv
                    for f in os.listdir(output_path):
                        full_path = os.path.join(output_path, f)

                        # keep merged.csv and metadata folders
                        if f in ("merged.csv", "_spark_metadata"):
                            continue

                        try:
                            if f.startswith("part-") and f.endswith(".csv"):
                                os.remove(full_path)

                            elif f.endswith(".crc") or f.endswith(".tmp"):
                                os.remove(full_path)

                        except Exception:
                            pass


                except Exception as e:
                    logger.error(f"CSV merge error: {e}")

                time.sleep(30)  # merge every 30 sec

        # start merge thread
        threading.Thread(target=merge_latest_files, daemon=True).start()
        # ---------------------------------------

        # now allow streaming to run forever
        file_query.awaitTermination()


        # console_query.awaitTermination()
        
        
    except Exception as e:
        logger.error(f"Error in main: {str(e)}")
        raise
    finally:
        logger.info("Stopping all streaming queries...")
        # if 'raw_query' in locals():
        #     raw_query.stop()
        if 'console_query' in locals():
            console_query.stop()
        if 'file_query' in locals():
            file_query.stop()
        logger.info("All streaming queries stopped")

if __name__ == "__main__":
    main()