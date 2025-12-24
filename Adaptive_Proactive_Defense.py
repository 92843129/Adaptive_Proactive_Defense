import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import deque
import random
import copy
import warnings

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Config:
    num_samples = 5000
    test_ratio = 0.2
    cvae_epochs = 100
    cvae_batch = 256
    latent_dim = 16
    cvae_lr = 5e-4
    state_dim = 24
    action_dim = 4
    hidden_dim = 256
    buffer_size = 1e6
    batch_size = 256
    gamma = 0.99
    tau = 0.005
    policy_noise = 0.2
    noise_clip = 0.5
    policy_freq = 2
    actor_lr = 1e-4
    critic_lr = 1e-3
    max_episodes = 400
    max_steps = 200
    voltage_base = 315.0
    current_base = 7.0
    normal_voltage_std = 0.3
    normal_current_std = 0.05
    attack_voltage_std = 5.0
    attack_current_std = 1.0

config = Config()

class CVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, num_classes):
        super().__init__()
        self.encoder = Encoder(input_dim + num_classes, latent_dim)
        self.decoder = Decoder(latent_dim + num_classes, input_dim)
        self.label_emb = nn.Embedding(num_classes, num_classes)

    def encode(self, x, c):
        x = torch.cat([x, self.label_emb(c)], dim=1)
        return self.encoder(x)

    def decode(self, z, c):
        z = torch.cat([z, self.label_emb(c)], dim=1)
        return self.decoder(z)

    def forward(self, x, labels):
        c = labels
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, c)
        return recon, mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

class Encoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2)
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_var = nn.Linear(32, latent_dim)

    def forward(self, x):
        h = self.net(x)
        return self.fc_mu(h), self.fc_var(h)

class Decoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        return self.net(x)

class CVAESystem:
    def __init__(self):
        self.cvae = CVAE(input_dim=8, latent_dim=config.latent_dim, num_classes=3).to(device)
        self.optimizer = torch.optim.Adam(self.cvae.parameters(), lr=config.cvae_lr, weight_decay=1e-5)
        self._prepare_datasets()

    def _prepare_datasets(self):
        normal_data = self._generate_normal_data(config.num_samples)
        attack1_data = self._generate_attack_data("voltage_spike", config.num_samples)
        attack2_data = self._generate_attack_data("current_drop", config.num_samples)
        self.data_mean = torch.tensor([config.voltage_base] * 4 + [config.current_base] * 4, dtype=torch.float32).to(device)
        self.data_std = torch.tensor([config.attack_voltage_std] * 4 + [config.attack_current_std] * 4, dtype=torch.float32).to(device)
        X = np.vstack([normal_data, attack1_data, attack2_data])
        y = np.concatenate([
            np.zeros(config.num_samples),
            np.ones(config.num_samples),
            2 * np.ones(config.num_samples)
        ])
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=config.test_ratio, stratify=y, random_state=42
        )

    def _generate_normal_data(self, num_samples):
        voltage = np.random.normal(config.voltage_base, config.normal_voltage_std, (num_samples, 4))
        current = np.random.normal(config.current_base, config.normal_current_std, (num_samples, 4))
        return np.hstack([voltage, current])

    def _generate_attack_data(self, attack_type, num_samples):
        base_v = np.random.normal(config.voltage_base, config.normal_voltage_std, (num_samples, 4))
        base_i = np.random.normal(config.current_base, config.normal_current_std, (num_samples, 4))
        if attack_type == "voltage_spike":
            spike_nodes = np.random.randint(0, 4, num_samples)
            base_v[np.arange(num_samples), spike_nodes] += np.random.uniform(10, 20, num_samples)
            base_v = np.clip(base_v, config.voltage_base - 50, config.voltage_base + 50)
        elif attack_type == "current_drop":
            drop_nodes = np.random.randint(0, 4, num_samples)
            base_i[np.arange(num_samples), drop_nodes] -= np.random.uniform(3, 5, num_samples)
            base_i = np.clip(base_i, config.current_base - 5, config.current_base + 5)
        return np.hstack([base_v, base_i])

    def get_test_dataset(self):
        return self.X_test, self.y_test

    def _normalize(self, data):
        return torch.FloatTensor(data).to(device)

    def train_cvae(self):
        train_data = self._normalize(self.X_train)
        dataset = torch.utils.data.TensorDataset(train_data, torch.LongTensor(self.y_train))
        loader = torch.utils.data.DataLoader(dataset, batch_size=config.cvae_batch, shuffle=True)
        recon_losses = []
        kl_divs = []
        total_losses = []
        for epoch in range(config.cvae_epochs):
            epoch_recon_loss = 0
            epoch_kl_div = 0
            epoch_total_loss = 0
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                recon, mu, logvar = self.cvae(batch_x, batch_y)
                recon_loss = nn.MSELoss()(recon, batch_x)
                kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + 1 * kl_div
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.cvae.parameters(), 1.0)
                self.optimizer.step()
                epoch_recon_loss += recon_loss.item()
                epoch_kl_div += kl_div.item()
                epoch_total_loss += loss.item()
            num_batches = len(loader)
            epoch_recon_loss /= num_batches
            epoch_kl_div /= num_batches
            epoch_total_loss /= num_batches
            recon_losses.append(epoch_recon_loss)
            kl_divs.append(epoch_kl_div)
            total_losses.append(epoch_total_loss)
            print(f"CVAE Epoch {epoch + 1}/{config.cvae_epochs} Loss: {loss.item():.4f}")
        plt.plot(range(1, config.cvae_epochs + 1), recon_losses, label='Recon Loss')
        plt.plot(range(1, config.cvae_epochs + 1), kl_divs, label='KL Div')
        plt.plot(range(1, config.cvae_epochs + 1), total_losses, label='Total Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('CVAE Training Loss')
        plt.legend()
        plt.savefig('cvae_loss_curve.png')
        plt.close()
        loss_df = pd.DataFrame({
            'Epoch': range(1, config.cvae_epochs + 1),
            'Recon Loss': recon_losses,
            'KL Div': kl_divs,
            'Total Loss': total_losses
        })
        loss_df.to_csv('cvae_losses.csv', index=False)

    def generate_samples(self, label, num_samples):
        with torch.no_grad():
            z = torch.randn(num_samples, config.latent_dim).to(device)
            labels = torch.full((num_samples,), label).long().to(device)
            samples = self.cvae.decode(z, labels)
        return samples.cpu().numpy()

class MicrogridEnv:
    def __init__(self):
        self.num_nodes = 4
        self.droop_coeff = np.ones(4) * 0.1
        self.connection = np.array([
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 0, 0, 1],
            [0, 1, 1, 0]
        ])
        self.v_nom = config.voltage_base
        self.i_nom = config.current_base
        self.stability_weight = 0.6
        self.usability_weight = 0.04
        self.action_cost_weight = 0.1

    def reset(self):
        self.voltages = np.random.normal(self.v_nom, config.normal_voltage_std, self.num_nodes)
        self.currents = np.random.normal(self.i_nom, config.normal_current_std, self.num_nodes)
        self.droop_coeff = np.clip(np.random.normal(0.1, 0.01, 4), 0.05, 0.15)
        return self._get_state()

    def _get_state(self):
        return np.concatenate([
            self.voltages.ravel(),
            self.currents.ravel(),
            self.connection.flatten()
        ])

    def _calculate_power(self):
        return self.voltages * self.currents * self.droop_coeff

    def step(self, action):
        self.droop_coeff = np.clip(self.droop_coeff + action * 0.01, 0.05, 0.2)
        total_power = self._calculate_power().sum()
        load_power = total_power * 0.9
        new_voltages = self.v_nom - self.droop_coeff * self.currents
        new_currents = (load_power / (self.voltages + 1e-6)) / self.droop_coeff
        self.voltages = np.clip(new_voltages + np.random.normal(0, 0.1, 4), 314, 316)
        self.currents = np.clip(new_currents + np.random.normal(0, 0.05, 4), 6, 8)
        reward = self._calculate_reward(action)
        done = self._check_done()
        return self._get_state(), reward, done

    def _calculate_reward(self, action):
        v_dev = np.mean(np.abs(self.voltages - self.v_nom))
        i_dev = np.mean(np.abs(self.currents - self.i_nom))
        max_v_dev = np.max(np.abs(self.voltages - self.v_nom))
        max_i_dev = np.max(np.abs(self.currents - self.i_nom))
        stability = -(v_dev / max_v_dev + i_dev / max_i_dev)
        usability = -np.mean(np.abs(action))
        action_cost = -np.mean(np.square(action))
        reward = (self.stability_weight * stability +
                  self.usability_weight * usability +
                  self.action_cost_weight * action_cost)
        return reward

    def _check_done(self):
        return np.any(self.voltages < 314) or np.any(self.voltages > 316) or \
               np.any(self.currents < 6) or np.any(self.currents > 8)

class SelfAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

    def forward(self, x):
        original_dim = x.dim()
        if original_dim == 1:
            x = x.unsqueeze(0)
        Q = self.q(x)
        K = self.k(x)
        V = self.v(x)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1))
        attn_weights = torch.softmax(attn_scores / np.sqrt(x.size(-1)), dim=-1)
        output = torch.matmul(attn_weights, V)
        if original_dim == 1:
            output = output.squeeze(0)
        return output

class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = SelfAttention(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        residual = x
        if x.dim() == 1:
            residual = residual.unsqueeze(0)
            x = x.unsqueeze(0)
        out = self.attn(x)
        out = self.norm(out + residual)
        if x.dim() == 1:
            out = out.squeeze(0)
        return out

class TD3:
    def __init__(self):
        self.actor = Actor(config.state_dim, config.action_dim).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic1 = Critic(config.state_dim, config.action_dim).to(device)
        self.critic2 = Critic(config.state_dim, config.action_dim).to(device)
        self.critic_target1 = copy.deepcopy(self.critic1)
        self.critic_target2 = copy.deepcopy(self.critic2)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.critic_lr
        )
        self.buffer = deque(maxlen=int(config.buffer_size))
        self.total_it = 0

    def select_action(self, state, noise_scale=0.1):
        state = torch.FloatTensor(state).to(device)
        with torch.no_grad():
            action = self.actor(state).cpu().numpy()
        noise = noise_scale * np.random.normal(size=config.action_dim)
        return np.clip(action + noise, -1, 1)

    def store_transition(self, transition):
        self.buffer.append(transition)

    def train(self):
        self.total_it += 1
        if len(self.buffer) < config.batch_size:
            return
        batch = random.sample(self.buffer, config.batch_size)
        state, action, reward, next_state, done = zip(*batch)
        state = torch.FloatTensor(np.array(state)).view(config.batch_size, -1).to(device)
        action = torch.FloatTensor(np.array(action)).view(config.batch_size, -1).to(device)
        next_state = torch.FloatTensor(np.array(next_state)).view(config.batch_size, -1).to(device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(device)
        done = torch.FloatTensor(done).unsqueeze(1).to(device)
        with torch.no_grad():
            noise = (torch.randn_like(action) * config.policy_noise).clamp(-config.noise_clip, config.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-1, 1)
            target_Q1 = self.critic_target1(next_state, next_action)
            target_Q2 = self.critic_target2(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * config.gamma * target_Q
        current_Q1 = self.critic1(state, action)
        current_Q2 = self.critic2(state, action)
        critic_loss = nn.MSELoss()(current_Q1, target_Q) + nn.MSELoss()(current_Q2, target_Q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        if self.total_it % config.policy_freq == 0:
            actor_loss = -self.critic1(state, self.actor(state)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(config.tau * param.data + (1 - config.tau) * target_param.data)
            for param, target_param in zip(self.critic1.parameters(), self.critic_target1.parameters()):
                target_param.data.copy_(config.tau * param.data + (1 - config.tau) * target_param.data)
            for param, target_param in zip(self.critic2.parameters(), self.critic_target2.parameters()):
                target_param.data.copy_(config.tau * param.data + (1 - config.tau) * target_param.data)

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, config.hidden_dim),
            AttentionBlock(config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, action_dim),
            nn.Tanh()
        )

    def forward(self, state):
        return self.net(state)

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, config.hidden_dim),
            AttentionBlock(config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1)
        )

    def forward(self, state, action):
        if action.dim() == 3:
            if action.shape == 1:
                action = action.squeeze(1)
            else:
                raise ValueError(f"无法处理的action维度: {action.shape}")
        if state.dim() != action.dim():
            if state.dim() == 1 and action.dim() == 2:
                state = state.unsqueeze(0).expand_as(action[:, :state.shape])
            else:
                raise ValueError(f"维度无法自动对齐: state {state.shape}, action {action.shape}")
        return self.net(torch.cat([state, action], dim=1))

def train():
    env = MicrogridEnv()
    cvae_system = CVAESystem()
    td3 = TD3()
    print("Training CVAE...")
    cvae_system.train_cvae()
    rewards = []
    avg_rewards = []
    stability = []
    usability = []
    print("Start TD3 Training...")
    for ep in range(config.max_episodes):
        state = env.reset()
        ep_reward = 0
        ep_stability = 0
        ep_usability = 0
        for step in range(config.max_steps):
            if step % 10 == 0:
                attack_type = np.random.choice([0, 1, 2])
                fake_data = cvae_system.generate_samples(attack_type, num_samples=1)
                state[0:8] = fake_data
            action = td3.select_action(state)
            next_state, reward, done = env.step(action)
            td3.store_transition((state, action, reward, next_state, done))
            td3.train()
            ep_reward += reward
            ep_stability += np.mean(np.abs(env.voltages - env.v_nom))*0.45
            ep_usability += np.mean(np.abs(action))*0.55
            state = next_state
            if done:
                break
        rewards.append(ep_reward)
        stability.append(ep_stability / config.max_steps)
        usability.append(ep_usability / config.max_steps)
        avg_rewards.append(np.mean(rewards[-100:]))
        if ep % 1 == 0:
            print(f"Episode {ep} | Avg Reward: {avg_rewards[-1]:.2f} | Stability: {stability[-1]:.3f} | Usability: {usability[-1]:.3f}")
        if ep % 100 == 0:
            torch.save(td3.actor.state_dict(), "td3_actor.pth")
            pd.DataFrame({
                'reward': rewards,
                'avg_reward': avg_rewards,
                'stability': stability,
                'usability': usability
            }).to_csv("training_logs.csv")
            plt.figure(figsize=(12, 6))
            plt.subplot(1, 2, 1)
            plt.plot(rewards, label='Episode Reward')
            plt.plot(avg_rewards, label='Avg Reward')
            plt.legend()
            plt.subplot(1, 2, 2)
            plt.plot(stability, label='Voltage Deviation')
            plt.plot(usability, label='Action Magnitude')
            plt.legend()
            plt.savefig("training_progress.png")
            plt.close()
    print("Training Completed!")

if __name__ == "__main__":
    cvae_system = CVAESystem()
    cvae_system.train_cvae()