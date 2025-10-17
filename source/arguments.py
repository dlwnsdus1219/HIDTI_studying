import argparse
import os

def argparser():
    """Command line argument parser for HIDTI"""
    parser = argparse.ArgumentParser(description='HIDTI: Heterogeneous Information-based Drug-Target Interaction prediction')
    
    # Dataset path
    parser.add_argument('--dataset_path', type=str, default='../data/data/', 
                        help='Path to dataset directory')
    
    # Training parameters
    parser.add_argument('--num_epoch', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for training')
    
    # Output settings
    parser.add_argument('--output_path', type=str, default='results/',
                        help='Output directory path')
    
    # Learning parameters
    parser.add_argument('--learning_rate', type=float, default=1e-5,
                        help='Learning rate')
    
    # Model parameters
    parser.add_argument('--embedding_dim', type=int, default=300,
                        help='Embedding dimension')
    parser.add_argument('--hidden_dim', type=int, default=10, help='hidden dim')
    parser.add_argument('--train_valid_test_fold', type=str, default='1_1', help='train, valid, test fold')
    args = parser.parse_args()
    return args

def logging(message, FLAGS):
    """Simple logging function"""
    print(f"[LOG] {message}")
    
    # Create log file in output directory if it exists
    if hasattr(FLAGS, 'output_path') and FLAGS.output_path:
        log_path = os.path.join(FLAGS.output_path, 'training.log')
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, 'a') as f:
                f.write(f"{message}\n")
        except:
            pass  # Ignore logging errors