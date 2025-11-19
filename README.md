# Stock Predictor (Kafka + PySpark) - Scaffold

**What this repo contains**
- docker-compose.yml : Kafka + Zookeeper (local dev)
- producer/producer.py : Kafka producer that fetches price data (uses yfinance by default)
- producer/requirements.txt
- spark/train_model.py : Script to train a simple model on historical data and save it (joblib)
- spark/spark_streaming_job.py : PySpark Structured Streaming job that reads from Kafka, applies model, and writes predictions to a MySQL sink (simulated with CSV for dev)
- spark/requirements.txt
- utils/save_example_env.sh : helper to create .env file
- requirements-global.txt : common packages for local experimentation
- LICENSE
- explanation.txt : Project structure and step-by-step instructions

**Notes**
- This scaffold uses `yfinance` as a simple data source for Indian cash market symbols (works for development / learning but may be delayed).
- For production-grade real-time tick data in India you typically need a paid feed (NSE/BSE direct feeds or vendor like Interactive Brokers / IEX/Refinitiv). See explanation.txt for sources and limitations.
