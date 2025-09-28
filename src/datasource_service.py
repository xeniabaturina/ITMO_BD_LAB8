from flask import Flask, request, jsonify
import os
import sys
import time
import os
os.environ['SPARK_HOME'] = '/usr/local/lib/python3.9/dist-packages/pyspark'
sys.path.append('/usr/local/lib/python3.9/dist-packages/pyspark/python')
sys.path.append('/usr/local/lib/python3.9/dist-packages/pyspark/python/lib/py4j-0.10.9.7-src.zip')

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
import pandas as pd
import numpy as np
import logging
import mysql.connector
from datetime import datetime

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database configuration
MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "mysql-service"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", "rootpassword"),
    "database": os.getenv("MYSQL_DATABASE", "food_clustering")
}

def create_spark_session():
    """Create Spark session using local mode"""
    return SparkSession.builder \
        .appName("DataSourceService") \
        .master("local[*]") \
        .config("spark.driver.memory", "2g") \
        .config("spark.driver.cores", "2") \
        .config("spark.executor.memory", "2g") \
        .config("spark.executor.cores", "2") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.sql.shuffle.partitions", "4") \
        .getOrCreate()

def get_mysql_connection():
    """Get MySQL connection"""
    try:
        connection = mysql.connector.connect(**MYSQL_CONFIG)
        return connection
    except Exception as e:
        logger.error(f"MySQL connection failed: {e}")
        return None

def load_and_process_data(spark, max_records=50000):
    """Load and process food data"""
    try:
        # Load data from CSV file
        df = spark.read.option("header", "true").csv("/app/data/processed_food_data.csv")
        
        # Limit records if specified
        if max_records:
            df = df.limit(max_records)

        from pyspark.sql.functions import col, when, isnan, isnull
        from pyspark.sql.types import DoubleType
        
        # Define feature columns
        feature_columns = ["energy_100g", "proteins_100g", "carbohydrates_100g", "sugars_100g", "fat_100g", "saturated-fat_100g", "fiber_100g", "salt_100g", "sodium_100g"]

        for col_name in feature_columns:
            df = df.withColumn(col_name, col(col_name).cast(DoubleType()))
            df = df.withColumn(col_name, when(col(col_name).isNull() | isnan(col(col_name)), 0.0).otherwise(col(col_name)))
        
        # Prepare features
        assembler = VectorAssembler(inputCols=feature_columns, outputCol="features")
        feature_df = assembler.transform(df)
        
        return feature_df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return None

def export_to_mysql(feature_df):
    """Export processed data to MySQL"""
    try:
        # Convert to pandas for MySQL export
        pandas_df = feature_df.select("energy_100g", "proteins_100g", "carbohydrates_100g", "sugars_100g", "fat_100g", "saturated-fat_100g", "fiber_100g", "salt_100g", "sodium_100g").toPandas()
        
        # Get MySQL connection
        conn = get_mysql_connection()
        if not conn:
            return False
        
        cursor = conn.cursor()
        
        # Create a new run
        run_name = f"datasource_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        cursor.execute("""
            INSERT INTO model_runs (run_name, k_clusters, max_iter, seed, status)
            VALUES (%s, %s, %s, %s, %s)
        """, (run_name, 5, 200, 42, 'running'))
        
        run_id = cursor.lastrowid
        
        # Insert processed data
        for _, row in pandas_df.iterrows():
            cursor.execute("""
                INSERT INTO processed_data (run_id, energy, protein, carbs, sugar, fat, sat_fat, fiber, salt, sodium)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (run_id, row['energy_100g'], row['proteins_100g'], row['carbohydrates_100g'], row['sugars_100g'], 
                 row['fat_100g'], row['saturated-fat_100g'], row['fiber_100g'], row['salt_100g'], row['sodium_100g']))
        
        conn.commit()
        cursor.close()
        conn.close()
        
        logger.info(f"Exported {len(pandas_df)} records to MySQL with run_id={run_id}")
        return True
        
    except Exception as e:
        logger.error(f"Error exporting to MySQL: {e}")
        return False

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "service": "datasource-service"})

@app.route('/status', methods=['GET'])
def status():
    """Status endpoint"""
    # Check MySQL connection
    mysql_status = False
    try:
        conn = get_mysql_connection()
        if conn:
            mysql_status = True
            conn.close()
    except:
        pass
    
    return jsonify({
        "service": "datasource-service",
        "status": "running",
        "mysql_connected": mysql_status
    })

@app.route('/process-data', methods=['POST'])
def process_data():
    """Process and export data"""
    try:
        data = request.get_json()
        max_records = data.get('max_records', 50000)
        
        logger.info(f"Processing data with max_records={max_records}")
        
        # Create Spark session
        spark = create_spark_session()
        
        try:
            # Load and process data
            feature_df = load_and_process_data(spark, max_records)
            if feature_df is None:
                return jsonify({"error": "Failed to load data"}), 500
            
            # Export to MySQL
            export_success = export_to_mysql(feature_df)
            
            if not export_success:
                return jsonify({"error": "Failed to export to MySQL"}), 500
            
            # Get record count
            record_count = feature_df.count()
            
            result = {
                "success": True,
                "records_processed": record_count,
                "max_records": max_records,
                "mysql_export": export_success
            }
            
            logger.info(f"Data processing completed successfully: {record_count} records")
            return jsonify(result)
            
        finally:
            spark.stop()
            
    except Exception as e:
        logger.error(f"Error in process_data: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)
