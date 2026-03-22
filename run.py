#!/usr/bin/env python3
"""
Main entry point for RL Code Reviewer.

Usage:
    python run.py train --mock              # Run mock training (no GPU)
    python run.py train --config config.json # Full training with config
    python run.py evaluate --model models/best_model.pt  # Evaluate model
    python run.py serve                      # Start FastAPI server
    python run.py test                       # Run pytest
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))


def run_train(args):
    """Run training command."""
    from agent.ppo import PPOAgent
    from env.code_review_env import CodeReviewEnv, MockEncoder, CodeBERTEncoder
    from env.reward_model import MockRewardModel, RewardModel
    from tracking.mlflow_logger import MLflowLogger
    import numpy as np
    import torch

    # Load config
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
        print(f"Loaded config from {args.config}")
    else:
        # Default config
        config = {
            "episodes": 100 if args.mock else 1000,
            "steps_per_episode": 1,
            "batch_size": 64,
            "lr_policy": 3e-4,
            "lr_value": 1e-3,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_epsilon": 0.2,
            "entropy_coef": 0.01,
            "use_mock_encoder": args.mock,
            "use_mock_reward": args.mock,
            "device": "cpu" if args.mock else ("cuda" if torch.cuda.is_available() else "cpu"),
        }
        print("Using default config")

    print("=" * 60)
    print("RL Code Reviewer - Training")
    print("=" * 60)
    print(f"\nConfig: {json.dumps(config, indent=2)}")

    # Setup MLflow logger
    with MLflowLogger(experiment_name="rl-code-reviewer", tracking_uri="mlruns/") as logger:
        logger.log_config(config)

        # Create encoder
        if config.get("use_mock_encoder", True):
            print("\nUsing MockEncoder")
            encoder = MockEncoder(seed=42)
        else:
            print("\nLoading CodeBERT encoder...")
            encoder = CodeBERTEncoder()

        # Create reward model
        if config.get("use_mock_reward", True):
            print("Using MockRewardModel")
            reward_model = MockRewardModel(seed=42)
        else:
            print("Loading RewardModel...")
            reward_model_path = config.get("reward_model_path", "models/reward_model.pt")
            reward_model = RewardModel(
                model_path=reward_model_path if os.path.exists(reward_model_path) else None,
                device=config["device"],
            )

        # Reward function
        def reward_fn(state, action, feedback):
            return reward_model.score("def example(): pass", feedback)

        # Sample snippets
        snippets = [
            {
                "code": "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n-1)",
                "bug_type": "logic",
                "severity": 0.7,
                "num_lines": 4,
                "has_tests": 0,
                "is_function_level": 1,
                "language": "python",
                "complexity_score": 0.5,
                "revision_number": 0,
            },
            {
                "code": "def insecure_eval(user_input):\n    return eval(user_input)",
                "bug_type": "security",
                "severity": 0.9,
                "num_lines": 2,
                "has_tests": 0,
                "is_function_level": 1,
                "language": "python",
                "complexity_score": 0.2,
                "revision_number": 1,
            },
        ]

        # Create environment
        env = CodeReviewEnv(
            code_snippets=snippets,
            reward_fn=reward_fn,
            encoder=encoder,
        )

        # Create agent
        agent = PPOAgent(
            state_dim=784,
            action_dim=8,
            lr=config["lr_policy"],
            gamma=config["gamma"],
            gae_lambda=config["gae_lambda"],
            clip_epsilon=config["clip_epsilon"],
            entropy_coef=config["entropy_coef"],
            device=config["device"],
        )

        # Training loop
        print("\nStarting training...")
        episode_rewards = []
        episode_losses = []
        action_counts = {i: 0 for i in range(8)}

        for episode in range(config["episodes"]):
            obs, info = env.reset(seed=episode)
            action, log_prob, value = agent.select_action(obs)

            next_obs, reward, terminated, truncated, step_info = env.step(action)

            agent.store_transition(obs, action, reward, log_prob, value, terminated)
            episode_rewards.append(reward)
            action_counts[action] += 1

            # Update every batch_size steps
            if (episode + 1) % config["batch_size"] == 0:
                metrics = agent.update(next_value=0.0, next_done=True)
                if metrics:
                    episode_losses.append(metrics['policy_loss'])
                    logger.log_step(episode, metrics)

            # Log progress
            if (episode + 1) % 100 == 0:
                mean_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode+1}/{config['episodes']}: Mean Reward={mean_reward:.3f}")
                logger.log_step(episode, {"mean_reward": mean_reward})

        # Save model
        os.makedirs("models", exist_ok=True)
        model_path = "models/final_model.pt"
        agent.save(model_path)
        logger.log_model(model_path, "final_model")

        # Log final metrics
        final_mean_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
        logger.log_metrics_final({
            "mean_reward": final_mean_reward,
            "total_episodes": config["episodes"],
        })

        # Log action distribution
        logger.log_action_distribution(config["episodes"], action_counts)

        # Log training curves
        if episode_losses:
            logger.log_training_curves(episode_rewards, episode_losses)

        print("\n" + "=" * 60)
        print(f"Training complete! Final mean reward: {final_mean_reward:.3f}")
        print(f"Model saved to {model_path}")
        print("=" * 60)


def run_evaluate(args):
    """Run evaluation command."""
    from agent.ppo import PPOAgent
    from env.code_review_env import CodeReviewEnv, MockEncoder
    from env.reward_model import MockRewardModel
    import numpy as np

    print("=" * 60)
    print("RL Code Reviewer - Evaluation")
    print("=" * 60)

    model_path = args.model
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)

    print(f"\nLoading model from {model_path}")

    # Create components
    encoder = MockEncoder(seed=42)
    reward_model = MockRewardModel(seed=42)

    def reward_fn(state, action, feedback):
        return reward_model.score("def example(): pass", feedback)

    snippets = [
        {
            "code": "def example():\n    pass",
            "bug_type": "logic",
            "severity": 0.5,
            "num_lines": 2,
            "has_tests": 1,
            "is_function_level": 1,
            "language": "python",
            "complexity_score": 0.3,
            "revision_number": 0,
        },
    ]

    env = CodeReviewEnv(
        code_snippets=snippets,
        reward_fn=reward_fn,
        encoder=encoder,
    )

    agent = PPOAgent(state_dim=784, action_dim=8, device='cpu')
    agent.load(model_path)

    # Run evaluation
    num_episodes = args.episodes
    eval_rewards = []
    action_counts = {i: 0 for i in range(8)}

    print(f"\nRunning {num_episodes} evaluation episodes...")

    for episode in range(num_episodes):
        obs, info = env.reset(seed=10000 + episode)
        action, log_prob, value = agent.select_action(obs, deterministic=True)

        next_obs, reward, terminated, truncated, step_info = env.step(action)

        eval_rewards.append(reward)
        action_counts[action] += 1

    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"\nTotal Episodes: {num_episodes}")
    print(f"Mean Reward: {np.mean(eval_rewards):.3f}")
    print(f"Std Reward: {np.std(eval_rewards):.3f}")
    print(f"Min Reward: {np.min(eval_rewards):.3f}")
    print(f"Max Reward: {np.max(eval_rewards):.3f}")

    print("\nAction Distribution:")
    action_names = {
        0: "Security Brief",
        1: "Security Detailed",
        2: "Logic Brief",
        3: "Logic Detailed",
        4: "Style Brief",
        5: "Style Detailed",
        6: "Performance Brief",
        7: "Performance Detailed",
    }
    for action_id, count in sorted(action_counts.items()):
        pct = (count / num_episodes) * 100
        print(f"  {action_names[action_id]:<25} {count:>3} ({pct:>5.1f}%)")

    print("=" * 60)


def run_serve(args):
    """Run serve command."""
    import uvicorn

    print("=" * 60)
    print("RL Code Reviewer - Starting API Server")
    print("=" * 60)
    print(f"\nStarting server on {args.host}:{args.port}")
    print(f"Health check: http://{args.host}:{args.port}/health")
    print(f"API docs: http://{args.host}:{args.port}/docs")
    print("\nPress Ctrl+C to stop")
    print("=" * 60 + "\n")

    uvicorn.run(
        "serving.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def run_test(args):
    """Run test command."""
    print("=" * 60)
    print("RL Code Reviewer - Running Tests")
    print("=" * 60 + "\n")

    # Build pytest command
    cmd = ["python", "-m", "pytest", "tests/", "-v"]

    if args.coverage:
        cmd.extend(["--cov=agent", "--cov=env", "--cov=llm", "--cov-report=term-missing"])

    if args.match:
        cmd.extend(["-k", args.match])

    # Run pytest
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="RL Code Reviewer - Train and serve RL-based code review agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py train --mock                    # Quick mock training
  python run.py train --config config.json    # Full training
  python run.py evaluate --model models/final_model.pt
  python run.py serve --host 0.0.0.0 --port 8080
  python run.py test                           # Run all tests
  python run.py test --coverage               # With coverage report
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the RL agent")
    train_parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock components for quick testing (no GPU required)",
    )
    train_parser.add_argument(
        "--config",
        type=str,
        help="Path to training config JSON file",
    )
    train_parser.set_defaults(func=run_train)

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a trained model")
    eval_parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model checkpoint",
    )
    eval_parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes",
    )
    eval_parser.set_defaults(func=run_evaluate)

    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start the API server")
    serve_parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to",
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )
    serve_parser.set_defaults(func=run_serve)

    # Test command
    test_parser = subparsers.add_parser("test", help="Run tests")
    test_parser.add_argument(
        "--coverage",
        action="store_true",
        help="Run with coverage report",
    )
    test_parser.add_argument(
        "--match",
        type=str,
        help="Only run tests matching the given substring",
    )
    test_parser.set_defaults(func=run_test)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
