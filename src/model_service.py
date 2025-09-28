from flask import Flask, request, jsonify
import os
import sys
import time
# Set up Spark environment manually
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

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_spark_session():
    """Create Spark session using local mode (like the working solution)"""
    try:
        os.environ['SPARK_MASTER'] = 'local[*]'
        os.environ['SPARK_SUBMIT_DEPLOY_MODE'] = 'client'
        os.environ['SPARK_DRIVER_HOST'] = 'localhost'
        os.environ['SPARK_DRIVER_PORT'] = '7077'
        os.environ['SPARK_LOCAL_IP'] = '127.0.0.1'
        os.environ['SPARK_PUBLIC_DNS'] = 'localhost'

        return SparkSession.builder \
            .appName("ModelService") \
            .master("local[*]") \
            .config("spark.driver.memory", "2g") \
            .config("spark.driver.cores", "2") \
            .config("spark.executor.memory", "2g") \
            .config("spark.executor.cores", "2") \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .config("spark.sql.shuffle.partitions", "4") \
            .config("spark.kubernetes.enabled", "false") \
            .config("spark.submit.deployMode", "client") \
            .config("spark.master", "local[*]") \
            .config("spark.driver.host", "localhost") \
            .config("spark.driver.port", "7077") \
            .config("spark.local.ip", "127.0.0.1") \
            .config("spark.public.dns", "localhost") \
            .getOrCreate()
    except Exception as e:
        logger.error(f"Failed to create Spark session: {e}")
        raise

def load_and_process_data(spark):
    """Load and process food data"""
    try:
        data_path = "/app/data/processed_food_data.csv"
        logger.info(f"Loading data from: {data_path}")
        
        df = spark.read.option("header", "true").csv(data_path)
        logger.info(f"Successfully loaded {df.count()} records")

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
        
        logger.info("Data processing completed successfully")
        return feature_df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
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

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "service": "model-service"})

@app.route('/status', methods=['GET'])
def status():
    """Status endpoint"""
    return jsonify({
        "service": "model-service",
        "status": "running",
        "spark_available": True
    })

@app.route('/run-clustering', methods=['POST'])
def run_clustering():
    """Run clustering analysis"""
    try:
        data = request.get_json()
        k = data.get('k', 5)
        max_iter = data.get('max_iter', 200)
        seed = data.get('seed', 42)
        
        logger.info(f"Starting clustering with k={k}, max_iter={max_iter}, seed={seed}")
        
        # Create Spark session
        spark = create_spark_session()
        
        try:
            # Load and process data
            feature_df = load_and_process_data(spark)
            if feature_df is None:
                return jsonify({"error": "Failed to load data"}), 500
            
            # Run clustering
            model, predictions, silhouette_score = run_kmeans_clustering(
                spark, feature_df, k, max_iter, seed
            )
            
            if model is None:
                return jsonify({"error": "Clustering failed"}), 500
            
            # Collect results for response
            sample_predictions = predictions.select("prediction").limit(100).collect()
            cluster_counts = predictions.groupBy("prediction").count().collect()
            
            result = {
                "success": True,
                "silhouette_score": float(silhouette_score),
                "k": k,
                "max_iter": max_iter,
                "seed": seed,
                "sample_predictions": [int(row.prediction) for row in sample_predictions],
                "cluster_counts": {str(row.prediction): int(row['count']) for row in cluster_counts}
            }
            
            logger.info(f"Clustering completed successfully with silhouette score: {silhouette_score}")
            return jsonify(result)
            
        finally:
            spark.stop()
            
    except Exception as e:
        logger.error(f"Error in run_clustering: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8002, debug=True)
