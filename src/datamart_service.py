from flask import Flask, request, jsonify
import os
import sys
import time
import os
os.environ['SPARK_HOME'] = '/usr/local/lib/python3.9/dist-packages/pyspark'
sys.path.append('/usr/local/lib/python3.9/dist-packages/pyspark/python')
sys.path.append('/usr/local/lib/python3.9/dist-packages/pyspark/python/lib/py4j-0.10.9.7-src.zip')

from pyspark.sql import SparkSession
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler
import pandas as pd
import numpy as np
import logging
import mysql.connector
import clickhouse_connect
from datetime import datetime

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database configurations
MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "mysql-service"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", "rootpassword"),
    "database": os.getenv("MYSQL_DATABASE", "food_clustering")
}

CLICKHOUSE_CONFIG = {
    "host": os.getenv("CLICKHOUSE_HOST", "clickhouse-service"),
    "port": int(os.getenv("CLICKHOUSE_PORT", "9000")),
    "user": os.getenv("CLICKHOUSE_USER", "default"),
    "password": os.getenv("CLICKHOUSE_PASSWORD", ""),
    "database": os.getenv("CLICKHOUSE_DATABASE", "food_clustering")
}

def create_spark_session():
    """Create Spark session using local mode"""
    return SparkSession.builder \
        .appName("DataMartService") \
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

def get_clickhouse_connection():
    """Get ClickHouse connection"""
    try:
        client = clickhouse_connect.get_client(
            host=CLICKHOUSE_CONFIG["host"],
            port=CLICKHOUSE_CONFIG["port"],
            username=CLICKHOUSE_CONFIG["user"],
            password=CLICKHOUSE_CONFIG["password"],
            database=CLICKHOUSE_CONFIG["database"]
        )
        return client
    except Exception as e:
        logger.error(f"ClickHouse connection failed: {e}")
        return None

def sync_data_from_mysql_to_clickhouse():
    """Sync data from MySQL to ClickHouse"""
    try:
        # Get MySQL connection
        mysql_conn = get_mysql_connection()
        if not mysql_conn:
            return False
        
        # Get ClickHouse connection
        ch_client = get_clickhouse_connection()
        if not ch_client:
            mysql_conn.close()
            return False
        
        # Get data from MySQL
        cursor = mysql_conn.cursor()
        cursor.execute("""
            SELECT id, energy, protein, carbs, sugar, fat, sat_fat, fiber, salt, sodium
            FROM processed_data
            ORDER BY id
        """)
        
        data = cursor.fetchall()
        logger.info(f"Retrieved {len(data)} records from MySQL")
        
        # Insert into ClickHouse
        for row in data:
            ch_client.insert(
                'processed_data',
                [row],
                column_names=['id', 'energy', 'protein', 'carbs', 'sugar', 'fat', 'sat_fat', 'fiber', 'salt', 'sodium']
            )
        
        cursor.close()
        mysql_conn.close()
        ch_client.close()
        
        logger.info(f"Synced {len(data)} records to ClickHouse")
        return True
        
    except Exception as e:
        logger.error(f"Error syncing data: {e}")
        return False

def get_processed_data_from_clickhouse(spark, max_records=50000):
    """Get processed data from ClickHouse"""
    try:
        # Get ClickHouse connection
        ch_client = get_clickhouse_connection()
        if not ch_client:
            return None
        
        # Query data from ClickHouse
        query = f"""
            SELECT id, energy, protein, carbs, sugar, fat, sat_fat, fiber, salt, sodium
            FROM processed_data
            LIMIT {max_records}
        """
        
        result = ch_client.query(query)
        ch_client.close()
        
        if not result.result_rows:
            logger.warning("No data found in ClickHouse")
            return None
        
        # Convert to Spark DataFrame
        data = []
        for row in result.result_rows:
            data.append({
                'id': row[0],
                'energy': float(row[1]),
                'protein': float(row[2]),
                'carbs': float(row[3]),
                'sugar': float(row[4]),
                'fat': float(row[5]),
                'sat_fat': float(row[6]),
                'fiber': float(row[7]),
                'salt': float(row[8]),
                'sodium': float(row[9])
            })
        
        # Create Spark DataFrame
        df = spark.createDataFrame(data)
        
        # Prepare features
        feature_columns = ["energy_100g", "proteins_100g", "carbohydrates_100g", "sugars_100g", "fat_100g", "saturated-fat_100g", "fiber_100g", "salt_100g", "sodium_100g"]
        assembler = VectorAssembler(inputCols=feature_columns, outputCol="features")
        feature_df = assembler.transform(df)
        
        logger.info(f"Retrieved {len(data)} records from ClickHouse")
        return feature_df
        
    except Exception as e:
        logger.error(f"Error getting data from ClickHouse: {e}")
        return None

def run_kmeans_clustering(spark, feature_df, k=5, max_iter=200, seed=42):
    """Run K-means clustering"""
    try:
        # Initialize K-means
        kmeans = KMeans(
            k=k,
            maxIter=max_iter,
            seed=seed,
            featuresCol="features",
            predictionCol="prediction"
        )
        
        # Fit the model
        logger.info("Training K-means model...")
        model = kmeans.fit(feature_df)
        
        # Make predictions
        predictions = model.transform(feature_df)
        
        # Evaluate using silhouette score
        evaluator = ClusteringEvaluator(
            featuresCol="features",
            predictionCol="prediction",
            metricName="silhouette"
        )
        
        silhouette_score = evaluator.evaluate(predictions)
        logger.info(f"Silhouette Score: {silhouette_score:.4f}")
        
        return model, predictions, silhouette_score
        
    except Exception as e:
        logger.error(f"Error in clustering: {e}")
        return None, None, 0.0

def store_results_in_databases(predictions, silhouette_score):
    """Store clustering results in both MySQL and ClickHouse"""
    try:
        # Collect predictions
        predictions_data = predictions.select("id", "prediction").collect()
        
        # Store in MySQL
        mysql_conn = get_mysql_connection()
        if mysql_conn:
            cursor = mysql_conn.cursor()
            run_id = int(datetime.now().timestamp())
            
            # Create run record
            cursor.execute("""
                INSERT INTO model_runs (run_name, k_clusters, max_iter, seed, silhouette_score, status)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (f"datamart_run_{run_id}", 5, 200, 42, float(silhouette_score), 'completed'))
            
            # Store clustering results
            for row in predictions_data:
                cursor.execute("""
                    INSERT INTO clustering_results (run_id, data_id, cluster_id)
                    VALUES (%s, %s, %s)
                """, (run_id, row.id, row.prediction))
            
            mysql_conn.commit()
            cursor.close()
            mysql_conn.close()
            logger.info(f"Stored results in MySQL with run_id={run_id}")
        
        # Store in ClickHouse
        ch_client = get_clickhouse_connection()
        if ch_client:
            run_id = int(datetime.now().timestamp())
            
            # Prepare data for ClickHouse
            ch_data = []
            for row in predictions_data:
                ch_data.append([run_id, row.id, row.prediction])
            
            # Insert into ClickHouse
            ch_client.insert(
                'clustering_results',
                ch_data,
                column_names=['run_id', 'data_id', 'cluster_id']
            )
            
            ch_client.close()
            logger.info(f"Stored results in ClickHouse with run_id={run_id}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error storing results: {e}")
        return False

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "service": "datamart-service"})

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
    
    # Check ClickHouse connection
    ch_status = False
    try:
        ch_client = get_clickhouse_connection()
        if ch_client:
            ch_status = True
            ch_client.close()
    except:
        pass
    
    return jsonify({
        "service": "datamart-service",
        "status": "running",
        "mysql_connected": mysql_status,
        "clickhouse_connected": ch_status
    })

@app.route('/sync-data', methods=['POST'])
def sync_data():
    """Sync data from MySQL to ClickHouse"""
    try:
        success = sync_data_from_mysql_to_clickhouse()
        return jsonify({"success": success})
    except Exception as e:
        logger.error(f"Error in sync_data: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/run-clustering', methods=['POST'])
def run_clustering():
    """Run clustering analysis with DataMart integration"""
    try:
        data = request.get_json()
        k = data.get('k', 5)
        max_iter = data.get('max_iter', 200)
        seed = data.get('seed', 42)
        
        logger.info(f"Starting DataMart clustering with k={k}, max_iter={max_iter}, seed={seed}")
        
        # Create Spark session
        spark = create_spark_session()
        
        try:
            # Sync data
            logger.info("Syncing data from MySQL to ClickHouse...")
            sync_success = sync_data_from_mysql_to_clickhouse()
            if not sync_success:
                return jsonify({"error": "Failed to sync data"}), 500
            
            # Get processed data from ClickHouse
            feature_df = get_processed_data_from_clickhouse(spark)
            if feature_df is None:
                return jsonify({"error": "Failed to get data from ClickHouse"}), 500
            
            # Run clustering
            model, predictions, silhouette_score = run_kmeans_clustering(
                spark, feature_df, k, max_iter, seed
            )
            
            if model is None:
                return jsonify({"error": "Clustering failed"}), 500
            
            # Store results
            store_success = store_results_in_databases(predictions, silhouette_score)
            
            # Collect results for response
            sample_predictions = predictions.select("prediction").limit(100).collect()
            cluster_counts = predictions.groupBy("prediction").count().collect()
            
            result = {
                "success": True,
                "silhouette_score": float(silhouette_score),
                "k": k,
                "max_iter": max_iter,
                "seed": seed,
                "data_sync": sync_success,
                "results_stored": store_success,
                "sample_predictions": [row.prediction for row in sample_predictions],
                "cluster_counts": {str(row.prediction): row.count for row in cluster_counts}
            }
            
            logger.info(f"DataMart clustering completed successfully with silhouette score: {silhouette_score}")
            return jsonify(result)
            
        finally:
            spark.stop()
            
    except Exception as e:
        logger.error(f"Error in run_clustering: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8001, debug=True)
