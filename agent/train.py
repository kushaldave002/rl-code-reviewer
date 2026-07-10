"""
Training script for RL agent.

Main entry point for training the PPO agent on code review tasks.
"""

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.ppo import PPOAgent
from env.code_review_env import CodeReviewEnv, MockEncoder
from env.reward_model import RewardModel, MockRewardModel


@dataclass
class TrainingConfig:
    """Configuration for training the RL agent."""

    total_episodes: int = 10000
    rollout_steps: int = 512  # collect this many steps before each PPO update
    log_interval: int = 100
    save_interval: int = 1000
    model_save_dir: str = "models/"
    data_path: str = "data/preference_pairs.json"
    feedback_cache_path: str = "data/feedback_cache.json"
    reward_model_path: Optional[str] = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_mock_encoder: bool = False  # set True for fast testing
    use_mock_generator: bool = False
    use_mock_reward: bool = False
    mask_bug_type: bool = False  # ablation: zero out the bug-type one-hot in state
    reward_mode: str = "category_match"  # "category_match" or "learned"
    ppo_lr: float = 3e-4
    ppo_clip: float = 0.2
    entropy_coef: float = 0.01


def make_reward_fn(
    reward_model: Any,
    code_lookup: Dict[int, str],
    feedback_cache: Dict[str, str],
    local_to_global: Dict[int, int],
    current_idx: Dict[str, int],
):
    """
    Build a reward function bound to the *actual* code snippet currently
    active in the environment, scored against the *actual* feedback text
    generated for that (snippet, action) pair.

    The naive version of this function scored `reward_model.score("", feedback)`
    with a hardcoded empty string and a fixed placeholder feedback string that
    only varied by action -- reward never depended on the code being reviewed,
    so no policy trained against it could learn anything code-adaptive. This
    version looks up the real code and the real (Groq-generated) feedback for
    whichever snippet the env most recently reset() to.

    Args:
        reward_model: Trained RewardModel (or MockRewardModel).
        code_lookup: global snippet index -> code string.
        feedback_cache: "{global_idx}_{action}" -> real generated feedback text.
        local_to_global: maps the index CodeReviewEnv tracks internally
            (local to whatever snippet list it was constructed with) to the
            global index used by code_lookup/feedback_cache.
        current_idx: mutable single-key dict {"idx": local_idx}, updated by
            the caller after every env.reset() so this closure can see it.

    Returns:
        A callable matching CodeReviewEnv's reward_fn(state, action, feedback) signature.
    """

    def reward_fn(state: np.ndarray, action: int, feedback: str) -> float:
        global_idx = local_to_global[current_idx["idx"]]
        code = code_lookup.get(global_idx, "")
        real_feedback = feedback_cache.get(f"{global_idx}_{action}", feedback)
        return reward_model.score(code, real_feedback)

    return reward_fn


ACTION_TO_CATEGORY = {
    0: "security", 1: "security",
    2: "logic", 3: "logic",
    4: "style", 5: "style",
    6: "performance", 7: "performance",
}


def make_category_match_reward_fn(
    bug_type_lookup: Dict[int, str],
    local_to_global: Dict[int, int],
    current_idx: Dict[str, int],
):
    """
    reward = 1.0 if the chosen action's category matches the snippet's true
    bug_type, else 0.0.

    The learned Bradley-Terry reward model (make_reward_fn above) turned out
    to give an adaptive policy almost nothing to exploit: even after fixing
    the wiring bug and the sigmoid-margin bug, the gap between the reward
    model's oracle (best action per snippet) and its single best fixed
    action asymptoted around 0.02 -- inside the noise band of the reward
    itself (scripts/diagnose_reward_model.py). PPO trained against that
    signal reliably mode-collapsed to a single constant action, which is
    the mathematically correct response to a near-flat reward landscape,
    not a training bug.

    This reward is a deliberately simple, honest proxy with real headroom:
    oracle = 1.0, a constant-action baseline = frequency of the most common
    category (~0.28 on this dataset), so there's an actual signal for an
    adaptive policy to find. It also removes CodeBERT/the reward net/the
    feedback cache from the training loop entirely -- the code embedding is
    still what the *policy* conditions on, just not what the *reward* is
    computed from.

    Args:
        bug_type_lookup: global snippet index -> true bug_type string.
        local_to_global: env-local index -> global dataset index.
        current_idx: mutable {"idx": local_idx}, updated after every reset().

    Returns:
        A callable matching CodeReviewEnv's reward_fn(state, action, feedback) signature.
    """

    def reward_fn(state: np.ndarray, action: int, feedback: str) -> float:
        global_idx = local_to_global[current_idx["idx"]]
        true_bug_type = bug_type_lookup[global_idx]
        return 1.0 if ACTION_TO_CATEGORY[action] == true_bug_type else 0.0

    return reward_fn


def train(config: TrainingConfig) -> Dict[str, Any]:
    """
    Main training loop for the PPO agent.

    Args:
        config: Training configuration.

    Returns:
        Dictionary with training metrics and final model path.
    """
    print("=" * 60)
    print("Code Reviewer RL Training")
    print("=" * 60)
    print(f"Device: {config.device}")
    print(f"Total episodes: {config.total_episodes}")
    print(f"Rollout steps: {config.rollout_steps}")
    print(f"Using mock encoder: {config.use_mock_encoder}")
    print(f"Using mock generator: {config.use_mock_generator}")
    print(f"Using mock reward: {config.use_mock_reward}")
    print("-" * 60)

    # Create model save directory
    os.makedirs(config.model_save_dir, exist_ok=True)

    # 1. Load dataset
    # The Microsoft CodeReviewer dataset (150k PR pairs) referenced in the
    # original design was never actually downloaded by this loader in
    # practice -- load_codereviewer_dataset() always raised and fell through
    # to synthetic placeholders. We use a small hand-curated snippet set
    # instead (data/curated_snippets.py) and are upfront about the scope:
    # 40 real snippets, not 150k. load_codereviewer_dataset remains available
    # if you point it at a real HF dataset id.
    print("\n[1/4] Loading dataset...")
    if config.use_mock_encoder:
        dataset = []
        for i in range(100):
            bug_types = ["security", "logic", "style", "performance"]
            languages = ["python", "js", "java", "other"]
            dataset.append(
                {
                    "code": f"def example_{i}():\n    return {i}",
                    "feedback": f"Example feedback for function {i}",
                    "language": languages[i % 4],
                    "bug_type": bug_types[i % 4],
                    "severity": 0.5 + (i % 5) / 10.0,
                    "num_lines": 2 + (i % 10),
                    "has_tests": i % 2 == 0,
                    "is_function_level": 1,
                    "complexity_score": 0.1 + (i % 5) / 10.0,
                    "revision_number": i % 3,
                }
            )
    else:
        from data.curated_snippets import load_curated_snippets

        dataset = load_curated_snippets()
    print(f"Loaded {len(dataset)} code snippets")

    # Split dataset (index-preserving: feedback_cache.json is keyed by the
    # snippet's index in the *full* curated list, so we split indices, not
    # the dataset itself). 75/25 train/held-out -- with only 40 snippets
    # total, a held-out set any smaller stops being a meaningful eval sample.
    all_indices = list(range(len(dataset)))
    random.Random(42).shuffle(all_indices)
    n = len(all_indices)
    train_end = int(n * 0.75)
    train_idx = all_indices[:train_end]
    test_idx = all_indices[train_end:]

    train_data = [dataset[i] for i in train_idx]
    test_data = [dataset[i] for i in test_idx]
    print(f"Split: {len(train_data)} train, {len(test_data)} held-out")

    # 2. Initialize components
    print("\n[2/4] Initializing components...")

    # Encoder
    encoder = MockEncoder(seed=42) if config.use_mock_encoder else None

    code_lookup = {i: dataset[i]["code"] for i in range(len(dataset))}
    bug_type_lookup = {i: dataset[i]["bug_type"] for i in range(len(dataset))}

    # train_idx maps env-local index (0..len(train_data)) -> global dataset index
    local_to_global = {local: glob for local, glob in enumerate(train_idx)}
    current_idx: Dict[str, int] = {"idx": 0}

    reward_model = None  # only populated for reward_mode="learned"
    if config.reward_mode == "category_match":
        reward_fn = make_category_match_reward_fn(bug_type_lookup, local_to_global, current_idx)
    else:
        if config.use_mock_reward:
            reward_model = MockRewardModel(seed=42)
        else:
            reward_model = RewardModel(model_path=config.reward_model_path, device=config.device)

        # Real feedback cache: "{global_idx}_{action}" -> Groq-generated text,
        # generated once by data/generate_feedback_cache.py. Falls back to a
        # mock cache (deterministic per-action strings) only in --mock mode.
        if config.use_mock_generator:
            feedback_cache: Dict[str, str] = {}
            for i in range(len(dataset)):
                for a in range(8):
                    feedback_cache[f"{i}_{a}"] = f"Mock feedback for action {a}"
        else:
            with open(config.feedback_cache_path, "r", encoding="utf-8") as f:
                feedback_cache = json.load(f)

        reward_fn = make_reward_fn(reward_model, code_lookup, feedback_cache, local_to_global, current_idx)

    env = CodeReviewEnv(
        code_snippets=train_data,
        reward_fn=reward_fn,
        encoder=encoder,
    )

    # PPO Agent
    agent = PPOAgent(
        state_dim=784,
        action_dim=8,
        lr=config.ppo_lr,
        clip_epsilon=config.ppo_clip,
        entropy_coef=config.entropy_coef,
        device=config.device,
    )
    print("Components initialized successfully")

    # 3. Start training
    print("\n[3/4] Starting training...")
    print("-" * 60)

    # Metrics tracking
    episode_rewards: List[float] = []
    all_metrics: Dict[str, List[float]] = {
        "policy_loss": [],
        "value_loss": [],
        "entropy_loss": [],
        "approx_kl": [],
    }

    # Training loop
    start_time = time.time()
    total_steps = 0
    current_rollout_steps = 0

    for episode in range(config.total_episodes):
        # Reset environment
        state, info = env.reset(seed=episode)
        current_idx["idx"] = info["snippet_idx"]

        if config.mask_bug_type:
            # Ablation: zero out the bug-type one-hot (state dims 768:772) so
            # the policy can only condition on the CodeBERT code embedding,
            # not an explicit category flag. See README for why this matters.
            state = state.copy()
            state[768:772] = 0.0

        # Agent selects action
        action, log_prob, value = agent.select_action(state)

        # Step environment (reward_fn looks up the real code + real
        # Groq-generated feedback for this snippet/action via current_idx)
        next_state, reward, terminated, truncated, step_info = env.step(action)

        # Store transition
        agent.store_transition(state, action, reward, log_prob, value, terminated)

        episode_rewards.append(reward)
        current_rollout_steps += 1
        total_steps += 1

        # Update when rollout buffer is full
        effective_rollout = min(config.rollout_steps, max(32, config.total_episodes // 10))
        if current_rollout_steps >= effective_rollout:
            print(f"  Updating policy after {current_rollout_steps} steps...")
            metrics = agent.update(next_value=0.0, next_done=True)

            if metrics:
                for key, value in metrics.items():
                    if key in all_metrics and isinstance(value, float):
                        all_metrics[key].append(value)

            current_rollout_steps = 0

        # Logging
        if (episode + 1) % config.log_interval == 0:
            recent_rewards = episode_rewards[-100:] if len(episode_rewards) >= 100 else episode_rewards
            mean_reward = np.mean(recent_rewards)
            std_reward = np.std(recent_rewards)

            elapsed = time.time() - start_time
            eps_per_sec = (episode + 1) / elapsed if elapsed > 0 else 0

            print(f"Episode {episode + 1}/{config.total_episodes}")
            print(f"  Mean reward (last 100): {mean_reward:.3f} ± {std_reward:.3f}")
            print(f"  Total steps: {total_steps}")
            print(f"  Speed: {eps_per_sec:.1f} episodes/sec")

            if all_metrics["policy_loss"]:
                print(f"  Policy loss: {all_metrics['policy_loss'][-1]:.4f}")
                print(f"  Value loss: {all_metrics['value_loss'][-1]:.4f}")
                print(f"  Entropy loss: {all_metrics['entropy_loss'][-1]:.4f}")
                print(f"  Approx KL: {all_metrics['approx_kl'][-1]:.6f}")

        # Save checkpoint
        if (episode + 1) % config.save_interval == 0:
            checkpoint_path = os.path.join(
                config.model_save_dir, f"checkpoint_{episode + 1}.pt"
            )
            agent.save(checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path}")

    # Final update for any remaining transitions
    if current_rollout_steps > 0:
        print(f"\n  Final update with {current_rollout_steps} remaining steps...")
        metrics = agent.update(next_value=0.0, next_done=True)
        if metrics:
            for key, value in metrics.items():
                if key in all_metrics and isinstance(value, float):
                    all_metrics[key].append(value)

    # 4. Finalize training
    print("\n[4/4] Finalizing training...")

    # Save final model
    final_model_path = os.path.join(config.model_save_dir, "final_model.pt")
    agent.save(final_model_path)
    print(f"Saved final model: {final_model_path}")

    # Save config
    config_path = os.path.join(config.model_save_dir, "training_config.json")
    with open(config_path, "w") as f:
        json.dump(asdict(config), f, indent=2)
    print(f"Saved training config: {config_path}")

    # Final metrics
    final_metrics = {
        "mean_reward": np.mean(episode_rewards) if episode_rewards else 0.0,
        "std_reward": np.std(episode_rewards) if episode_rewards else 0.0,
        "final_policy_loss": all_metrics["policy_loss"][-1] if all_metrics["policy_loss"] else 0.0,
        "final_value_loss": all_metrics["value_loss"][-1] if all_metrics["value_loss"] else 0.0,
        "final_entropy_loss": all_metrics["entropy_loss"][-1] if all_metrics["entropy_loss"] else 0.0,
        "final_approx_kl": all_metrics["approx_kl"][-1] if all_metrics["approx_kl"] else 0.0,
        "total_steps": total_steps,
        "training_time_sec": time.time() - start_time,
    }

    metrics_path = os.path.join(config.model_save_dir, "final_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Saved final metrics: {metrics_path}")

    # Full per-episode reward history, for plotting a real training curve
    # (final_metrics.json only has the end-of-run aggregate).
    history_path = os.path.join(config.model_save_dir, "reward_history.json")
    with open(history_path, "w") as f:
        json.dump({"episode_rewards": episode_rewards, **all_metrics}, f)
    print(f"Saved reward history: {history_path}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)

    def make_eval_reward_fn(eval_local_to_global: Dict[int, int], eval_current_idx: Dict[str, int]):
        """Same reward_mode as training, rebound to whatever snippet list (e.g. the held-out split) is being evaluated."""
        if config.reward_mode == "category_match":
            return make_category_match_reward_fn(bug_type_lookup, eval_local_to_global, eval_current_idx)
        with open(config.feedback_cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f) if not config.use_mock_generator else {
                f"{i}_{a}": f"Mock feedback for action {a}" for i in range(len(dataset)) for a in range(8)
            }
        return make_reward_fn(reward_model, code_lookup, cache, eval_local_to_global, eval_current_idx)

    return {
        "model_path": final_model_path,
        "metrics": final_metrics,
        "config": asdict(config),
        "dataset": dataset,
        "test_idx": test_idx,
        "make_eval_reward_fn": make_eval_reward_fn,
    }


ACTION_NAMES = [
    "security_brief", "security_detailed",
    "logic_brief", "logic_detailed",
    "style_brief", "style_detailed",
    "performance_brief", "performance_detailed",
]


def evaluate(
    agent: PPOAgent,
    env: CodeReviewEnv,
    reward_fn_factory: Any,
    local_to_global: Dict[int, int],
    n_episodes: int = 100,
    mask_bug_type: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate the agent greedily (no exploration) on held-out snippets,
    scoring the real generated feedback for whatever action it picks.
    """
    print("\n" + "-" * 60)
    print(f"Evaluating agent for {n_episodes} episodes (greedy)")
    print("-" * 60)

    current_idx: Dict[str, int] = {"idx": 0}
    env.reward_fn = reward_fn_factory(local_to_global, current_idx)

    rewards: List[float] = []
    action_counts = [0] * 8

    for episode in range(n_episodes):
        state, info = env.reset(seed=10000 + episode)
        current_idx["idx"] = info["snippet_idx"]

        if mask_bug_type:
            state = state.copy()
            state[768:772] = 0.0

        action, _, _ = agent.select_action(state, deterministic=True)
        action_counts[action] += 1

        _, reward, _, _, _ = env.step(action)
        rewards.append(reward)

    mean_reward = float(np.mean(rewards)) if rewards else 0.0
    std_reward = float(np.std(rewards)) if rewards else 0.0
    action_distribution = {ACTION_NAMES[i]: action_counts[i] for i in range(8)}

    print(f"\nEvaluation Results:")
    print(f"  Mean reward: {mean_reward:.3f} +/- {std_reward:.3f}")
    print(f"\n  Action Distribution:")
    for name, count in action_distribution.items():
        pct = 100 * count / n_episodes if n_episodes > 0 else 0
        print(f"    {name}: {count} ({pct:.1f}%)")

    return {
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "action_distribution": action_distribution,
        "rewards": rewards,
    }


def evaluate_baseline(
    env: CodeReviewEnv,
    reward_fn_factory: Any,
    local_to_global: Dict[int, int],
    n_episodes: int = 100,
    policy: str = "random",
    fixed_action: int = 0,
) -> Dict[str, Any]:
    """
    Non-learned baselines scored the same way as evaluate(), for a fair
    comparison table:
      - "random": uniformly sample an action every episode
      - "fixed": always emit the same single action (best fixed template)
    """
    current_idx: Dict[str, int] = {"idx": 0}
    env.reward_fn = reward_fn_factory(local_to_global, current_idx)

    rng = np.random.default_rng(123)
    rewards: List[float] = []

    for episode in range(n_episodes):
        _, info = env.reset(seed=10000 + episode)
        current_idx["idx"] = info["snippet_idx"]

        action = int(rng.integers(0, 8)) if policy == "random" else fixed_action
        _, reward, _, _, _ = env.step(action)
        rewards.append(reward)

    return {"mean_reward": float(np.mean(rewards)), "std_reward": float(np.std(rewards)), "rewards": rewards}


def find_best_fixed_action(
    env: CodeReviewEnv,
    reward_fn_factory: Any,
    local_to_global: Dict[int, int],
    n_episodes: int = 100,
) -> int:
    """Sweep all 8 fixed actions on the same held-out episodes, return the best one."""
    best_action, best_mean = 0, -float("inf")
    for a in range(8):
        result = evaluate_baseline(
            env, reward_fn_factory, local_to_global,
            n_episodes=n_episodes, policy="fixed", fixed_action=a,
        )
        if result["mean_reward"] > best_mean:
            best_mean, best_action = result["mean_reward"], a
    return best_action


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Train PPO agent for code review feedback generation"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with all mocks (no GPU needed). Runs 200 episodes for testing.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON config file",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override total episodes from config",
    )
    parser.add_argument(
        "--mask-bug-type",
        action="store_true",
        help="Ablation: zero out the bug-type one-hot in the state so the policy "
             "can only condition on the CodeBERT code embedding.",
    )
    parser.add_argument(
        "--model-save-dir",
        type=str,
        default=None,
        help="Override model_save_dir from config",
    )
    parser.add_argument(
        "--reward-model-path",
        type=str,
        default=None,
        help="Path to a trained reward model checkpoint (models/reward_model.pt from "
             "agent/train_reward.py). Only used with --reward-mode learned; also needed "
             "to keep ablation runs comparable -- pass the same path to both.",
    )
    parser.add_argument(
        "--reward-mode",
        type=str,
        choices=["category_match", "learned"],
        default=None,
        help="'category_match' (default, shipped): 1.0 if the chosen action's category "
             "matches the snippet's true issue, else 0.0. 'learned': the Bradley-Terry "
             "reward model -- see CONTRIBUTING.md for why this didn't ship.",
    )

    args = parser.parse_args()

    # Load config from file or use defaults
    if args.config and os.path.exists(args.config):
        with open(args.config, "r") as f:
            config_dict = json.load(f)
        config = TrainingConfig(**config_dict)
        print(f"Loaded config from {args.config}")
    else:
        config = TrainingConfig()

    # Override with command line args
    if args.mock:
        config.use_mock_encoder = True
        config.use_mock_generator = True
        config.use_mock_reward = True
        config.total_episodes = 200
        config.device = "cpu"
        print("\n*** MOCK MODE: Running with all mocks (no GPU required) ***\n")

    if args.episodes is not None:
        config.total_episodes = args.episodes
    if args.mask_bug_type:
        config.mask_bug_type = True
    if args.model_save_dir is not None:
        config.model_save_dir = args.model_save_dir
    if args.reward_model_path is not None:
        config.reward_model_path = args.reward_model_path
    if args.reward_mode is not None:
        config.reward_mode = args.reward_mode

    # Print config summary
    print("\nTraining Configuration:")
    print("-" * 40)
    for key, value in asdict(config).items():
        print(f"  {key}: {value}")
    print("-" * 40)

    # Run training
    results = train(config)

    # Evaluate on the held-out split train() carved out, reusing the same
    # trained reward model and real feedback cache (no re-created components,
    # no fresh randomly-initialized reward model -- that was silently
    # replacing the trained one before).
    print("\n" + "=" * 60)
    print("Running final evaluation...")

    dataset = results["dataset"]
    test_idx = results["test_idx"]
    make_eval_reward_fn = results["make_eval_reward_fn"]
    test_data = [dataset[i] for i in test_idx]
    local_to_global = {local: glob for local, glob in enumerate(test_idx)}

    encoder = MockEncoder(seed=42) if config.use_mock_encoder else None
    eval_env = CodeReviewEnv(
        code_snippets=test_data,
        reward_fn=lambda s, a, f: 0.0,  # overwritten inside evaluate()/evaluate_baseline()
        encoder=encoder,
    )

    # Load trained agent
    agent = PPOAgent(state_dim=784, action_dim=8, device=config.device)
    agent.load(results["model_path"])

    eval_results = evaluate(
        agent, eval_env, make_eval_reward_fn, local_to_global,
        n_episodes=100, mask_bug_type=config.mask_bug_type,
    )

    # Baselines, scored on the same held-out snippets with the same reward
    # function, so the comparison is apples-to-apples.
    random_baseline = evaluate_baseline(
        eval_env, make_eval_reward_fn, local_to_global,
        n_episodes=100, policy="random",
    )
    best_fixed_action = find_best_fixed_action(
        eval_env, make_eval_reward_fn, local_to_global, n_episodes=100,
    )
    fixed_baseline = evaluate_baseline(
        eval_env, make_eval_reward_fn, local_to_global,
        n_episodes=100, policy="fixed", fixed_action=best_fixed_action,
    )

    eval_results["random_baseline_mean_reward"] = random_baseline["mean_reward"]
    eval_results["fixed_best_baseline_mean_reward"] = fixed_baseline["mean_reward"]
    eval_results["fixed_best_baseline_action"] = ACTION_NAMES[best_fixed_action]
    eval_results["mask_bug_type"] = config.mask_bug_type

    # Save evaluation results
    eval_path = os.path.join(config.model_save_dir, "eval_results.json")
    with open(eval_path, "w") as f:
        json.dump(eval_results, f, indent=2)
    print(f"\nSaved evaluation results: {eval_path}")

    # Print summary table
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<30} {'Value':>20}")
    print("-" * 60)
    print(f"{'Total Episodes':<30} {config.total_episodes:>20}")
    print(f"{'Mean Reward (Train)':<30} {results['metrics']['mean_reward']:>20.3f}")
    print(f"{'Mean Reward (RL Policy, held-out)':<30} {eval_results['mean_reward']:>20.3f}")
    print(f"{'Mean Reward (Random baseline)':<30} {random_baseline['mean_reward']:>20.3f}")
    print(f"{'Mean Reward (Best fixed action)':<30} {fixed_baseline['mean_reward']:>20.3f}")
    print(f"{'Final Policy Loss':<30} {results['metrics']['final_policy_loss']:>20.4f}")
    print(f"{'Final Value Loss':<30} {results['metrics']['final_value_loss']:>20.4f}")
    print(f"{'Final Entropy Loss':<30} {results['metrics']['final_entropy_loss']:>20.4f}")
    print(f"{'Model Saved To':<30} {results['model_path']:>20}")
    print("=" * 60)


if __name__ == "__main__":
    main()
