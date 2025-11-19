"""Kafka producer that fetches price data and pushes JSON messages to a Kafka topic.
Uses yfinance for simplicity (good for learning; may be delayed for Indian symbols).
"""
import time, json, os
from kafka import KafkaProducer
import yfinance as yf

KAFKA_BOOTSTRAP = os.getenv('KAFKA_BOOTSTRAP', 'localhost:29092')
TOPIC = os.getenv('KAFKA_TOPIC', 'stock-ticks')
# List of stock symbols to track (NSE stocks use .NS suffix)
SYMBOLS = os.getenv('SYMBOLS', 'RELIANCE.NS,TCS.NS,HDFCBANK.NS,INFY.NS,ICICIBANK.NS').split(',')
INTERVAL_SEC = int(os.getenv('INTERVAL_SEC', '5'))  # Time between fetches for each symbol

def get_quote(symbol):
    t = yf.Ticker(symbol)
    data = t.history(period='1d', interval='1m')
    if data.empty:
        return None
    last = data.iloc[-1]
    return {
        'symbol': symbol,
        'timestamp': str(last.name),
        'open': float(last['Open']),
        'high': float(last['High']),
        'low': float(last['Low']),
        'close': float(last['Close']),
        'volume': int(last['Volume'])
    }

def main():
    producer = KafkaProducer(bootstrap_servers=[KAFKA_BOOTSTRAP],
    value_serializer=lambda v: json.dumps(v).encode('utf-8'))
    print(f'Producer started, sending to {KAFKA_BOOTSTRAP} topic {TOPIC}')
    print(f'Tracking symbols: {SYMBOLS}')
    
    while True:
        for symbol in SYMBOLS:
            try:
                quote = get_quote(symbol)
                if quote:
                    producer.send(TOPIC, quote)
                    producer.flush()
                    print('Sent', quote)
                else:
                    print(f'No data for {symbol}')
                time.sleep(1)  # Small delay between symbol fetches
            except Exception as e:
                print(f'Error fetching {symbol}: {e}')
        
        # Sleep for the remaining interval after all symbols are processed
        time.sleep(max(1, INTERVAL_SEC - len(SYMBOLS)))

if __name__ == '__main__':
    main()
