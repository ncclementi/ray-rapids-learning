
# Ray Tune Hyperparameter Tuning Example for cuML Random Forest

from cuml.datasets.classification import make_classification
from cuml.ensemble import RandomForestClassifier
from cuml.metrics import accuracy_score
from cuml.model_selection import train_test_split
import ray
from ray import tune
from ray.tune import TuneConfig, RunConfig


def train_rf(config, data_dict):
    """
    Training function for Ray Tune.
    
    Args:
        config: Dictionary of hyperparameters from Ray Tune
        data_dict: Dictionary containing training and test data
    """
    # Extract data
    X_train = data_dict["X_train"]
    X_test = data_dict["X_test"]
    y_train = data_dict["y_train"]
    y_test = data_dict["y_test"]
    
    # Initialize cuML Random Forest with hyperparameters from config
    rf = RandomForestClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        max_features=config["max_features"],
        random_state=42
    )
    
    # Train the model
    rf.fit(X_train, y_train)
    
    # Evaluate on test set
    predictions = rf.predict(X_test)
    
    # Calculate accuracy using cuML's metric function
    score = accuracy_score(y_test, predictions)
    
    # Report metrics back to Ray Tune
    return {"accuracy": score}


def main():
    """Main function to run Ray Tune hyperparameter search."""
    
    # Initialize Ray with resource constraints
    ray.init(num_cpus=4, num_gpus=2)
    
    print(f"Ray cluster resources: {ray.cluster_resources()}")
    
    # Generate synthetic classification dataset using cuML
    # not sure if worth it to create with cuML since we'll need to transfer data to the GPU anyway during trials,
    # so this might be counter productive here  
    print("Generating synthetic dataset...")
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_classes=2,
        random_state=42
    )
    
    # Split into train and test sets using cuML 
    # ##REVISIT I'M NOT IF CREATING WITH CUML IS WORTH IT HERE SINCE WE'LL NEED TO TRANSFER DATA TO THE GPU ANYWAY
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Store data in a dictionary to pass to training function
    # cuML functions automatically handle GPU data
    data_dict = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }
    
    
    # Define hyperparameter search space (small for easy testing)
    search_space = {
        "n_estimators": tune.grid_search([50, 100]),
        "max_depth": tune.grid_search([10, 20]),
        "max_features": tune.grid_search([0.5, 1.0])
    }
    
    
    # Using default random search algo
    tune_config = TuneConfig(
        metric="accuracy",
        mode="max",
    )
    
    run_config = RunConfig(
        name="rf_hyperparameter_tuning",
        storage_path="/raid/nclementi/git-repos/ray-rapids-learning/ray_results",
    )
    
    # Create a trainable with resources
    trainable = tune.with_resources(
        tune.with_parameters(train_rf, data_dict=data_dict),
        resources={"cpu": 2, "gpu": 1}  # Each trial uses 1 GPU and 2 CPUs
    )
    
    
    # Run the hyperparameter tuning
    tuner = tune.Tuner(
        trainable,
        param_space=search_space,
        tune_config=tune_config,
        run_config=run_config,
    )
    
    results = tuner.fit()
    
    # Get the best result
    best_result = results.get_best_result(metric="accuracy", mode="max")
    
    # Display results
    print()
    print("=" * 70)
    print("Hyperparameter Tuning Complete!")
    print("=" * 70)
    print()
    print("Best hyperparameters found:")
    print(f"  n_estimators: {best_result.config['n_estimators']}")
    print(f"  max_depth: {best_result.config['max_depth']}")
    print(f"  max_features: {best_result.config['max_features']}")
    print(f"Best test accuracy: {best_result.metrics['accuracy']:.4f}")
    print()
    
    
    # Clean up Ray results directory
    import shutil
    import os

    ray_results_path = "/raid/nclementi/git-repos/ray-rapids-learning/ray_results"
    if os.path.exists(ray_results_path):
        print(f"Cleaning Ray results directory: {ray_results_path}")
        shutil.rmtree(ray_results_path)

    # Shutdown Ray
    ray.shutdown()
    print("Ray shutdown complete.")


if __name__ == "__main__":
    main()

