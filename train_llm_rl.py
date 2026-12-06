import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from app.llm_model import load_tokenizer

BASE_MODEL_PATH = "app/llm_finetuned"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

NUM_EPOCHS = 15
MAX_NEW_TOKENS = 30
LR = 1e-5

# The fixed format we want the model to always follow.
REQUIRED_PREFIX = "That is a great question."
REQUIRED_SUFFIX = "Let me know if you have any other questions."

# A small, fixed set of prompts used to generate episodes during RL training.
TRAINING_PROMPTS = [
    "What is machine learning?",
    "How does a neural network work?",
    "What is the capital of France?",
    "Can you explain photosynthesis?",
    "What is reinforcement learning?",
    "How do computers store data?",
    "What causes rain?",
    "What is an algorithm?",
]


def reward_function(generated_text):
    """
    Reward the model for following the fixed answer format.
    Full credit for matching exactly, partial credit for getting
    the first/last word right, so there is still a learning signal
    before the model gets the full phrase correct.
    """
    text = generated_text.strip()
    reward = 0.0

    if text.startswith(REQUIRED_PREFIX):
        reward += 5.0
    elif text.lower().startswith(REQUIRED_PREFIX.split()[0].lower()):
        reward += 1.0

    if text.endswith(REQUIRED_SUFFIX):
        reward += 5.0
    elif REQUIRED_SUFFIX.split()[-1].lower().rstrip(".") in text.lower():
        reward += 1.0

    return reward


def generate_episode(model, tokenizer, prompt):
    """
    Generate one response token by token, keeping track of the
    log-probability of each sampled token. This is the "episode"
    whose total log-probability we need for the policy-gradient update,
    same idea as Module 11's Environment/Policy loop.
    """
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    generated_ids = input_ids
    log_probs = []

    for _ in range(MAX_NEW_TOKENS):
        outputs = model(generated_ids)
        next_token_logits = outputs.logits[0, -1, :]
        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        log_prob = torch.log(probs[next_token] + 1e-10)
        log_probs.append(log_prob)
        generated_ids = torch.cat([generated_ids, next_token.unsqueeze(0)], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break

    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    total_log_prob = torch.stack(log_probs).sum()
    return generated_text, total_log_prob


def train_one_epoch(model, tokenizer, optimizer):
    """
    One epoch of REINFORCE / policy-gradient training:
    1. Generate one episode (model response) per training prompt.
    2. Score each episode with the reward function.
    3. loss = -(log_prob * reward).mean(), same pattern as
       Module 11's Policy.compute_loss.
    4. Take a single gradient step.
    """
    batch_log_probs = []
    batch_rewards = []
    sample_text = None

    for prompt in TRAINING_PROMPTS:
        generated_text, log_prob = generate_episode(model, tokenizer, prompt)
        reward = reward_function(generated_text)
        batch_log_probs.append(log_prob)
        batch_rewards.append(reward)
        sample_text = generated_text

    rewards_tensor = torch.tensor(batch_rewards, device=DEVICE)
    log_probs_tensor = torch.stack(batch_log_probs)

    loss = -(log_probs_tensor * rewards_tensor).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    avg_reward = rewards_tensor.mean().item()
    return loss.item(), avg_reward, sample_text


if __name__ == "__main__":
    tokenizer = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH).to(DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(NUM_EPOCHS):
        loss, avg_reward, sample_text = train_one_epoch(model, tokenizer, optimizer)
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] loss={loss:.4f} avg_reward={avg_reward:.2f}")
        print(f"  Sample: {sample_text[:120]}")

    model.save_pretrained("app/llm_rl_finetuned")
    tokenizer.save_pretrained("app/llm_rl_finetuned")
    print("RL post-training complete. Model saved to app/llm_rl_finetuned")