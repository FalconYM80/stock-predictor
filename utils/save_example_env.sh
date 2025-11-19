#!/bin/bash
cat > .env <<EOF
KAFKA_BOOTSTRAP=localhost:9092
KAFKA_TOPIC=stock-ticks
SYMBOL=RELIANCE.NS
INTERVAL_SEC=5
MODEL_OUT=model.joblib
OUTPUT_PATH=/tmp/predictions
EOF
echo "Wrote .env"
