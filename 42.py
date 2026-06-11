#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第四阶段B：深度学习建模（LSTM）
功能: LSTM时间序列预测 + 可解释性分析
要求: 参数量≤50K、loss曲线、热力图、SHAP、Captum
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)


class LSTMPredictor(nn.Module):
    """LSTM模型 - 参数量≤50K"""

    def __init__(self, input_size=1, hidden_size=32, num_layers=1, output_size=1, dropout=0.1):
        super(LSTMPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        last_output = self.dropout(last_output)
        out = self.fc(last_output)
        return out, lstm_out, hidden


class LSTMModel:
    """LSTM深度学习模型类"""

    def plot_interactive_time_series(self, save_path='output/lstm_interactive.html'):
        """交互式时间序列图 - 双线（真实/预测）"""
        print("\n" + "=" * 80)
        print("📈 绘制交互式时间序列图")
        print("=" * 80)

        import plotly.graph_objects as go

        # 创建时间索引
        time_idx = np.arange(len(self.y_true))

        fig = go.Figure()

        # 真实值曲线
        fig.add_trace(go.Scatter(
            x=time_idx, y=self.y_true,
            mode='lines', name='真实温度',
            line=dict(color='blue', width=2),
            hovertemplate='样本: %{x}<br>真实温度: %{y:.1f}°C<extra></extra>'
        ))

        # 预测值曲线
        fig.add_trace(go.Scatter(
            x=time_idx, y=self.y_pred,
            mode='lines', name='预测温度',
            line=dict(color='red', width=2, dash='dash'),
            hovertemplate='样本: %{x}<br>预测温度: %{y:.1f}°C<extra></extra>'
        ))

        fig.update_layout(
            title='LSTM预测结果对比（真实值 vs 预测值）',
            xaxis_title='测试样本序号',
            yaxis_title='温度 (°C)',
            hovermode='x unified',
            template='plotly_white',
            width=1000,
            height=500,
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )

        fig.write_html(save_path)
        print(f"✅ 交互式时间序列图已保存: {save_path}")

    def plot_pca_clustering(self, save_path='output/lstm_pca_clustering.png'):
        """PCA降维聚类图"""
        print("\n" + "=" * 80)
        print("🎨 绘制PCA降维聚类图")
        print("=" * 80)

        from sklearn.decomposition import PCA

        # 将测试数据展平用于PCA
        X_flat = self.X_test.reshape(self.X_test.shape[0], -1)

        # PCA降维到2维
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_flat)

        # 使用预测误差作为颜色
        errors = np.abs(self.y_true - self.y_pred)

        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=errors, cmap='RdYlGn_r',
                              alpha=0.6, s=50, edgecolors='k', linewidth=0.5)
        cbar = plt.colorbar(scatter, label='预测误差 (°C)')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')
        plt.title('LSTM预测误差PCA降维聚类图\n(颜色越深表示预测误差越大)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ PCA聚类图已保存: {save_path}")

    def plot_captum_heatmap(self, attributions, save_path='output/captum_heatmap.png'):
        """Captum贡献度热力图"""
        print("\n" + "=" * 80)
        print("🔥 绘制Captum贡献度热力图")
        print("=" * 80)

        # 获取多个样本的贡献度
        n_samples = min(50, len(self.X_test))
        all_attributions = []

        from captum.attr import IntegratedGradients

        class WrappedModel(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, x):
                pred, _, _ = self.model(x.unsqueeze(1))
                return pred.squeeze()

        wrapped_model = WrappedModel(self.model).to(self.device)
        wrapped_model.eval()
        ig = IntegratedGradients(wrapped_model)
        baseline = torch.zeros(1, self.seq_length).to(self.device)

        for i in range(min(n_samples, len(self.X_test))):
            sample_input = torch.from_numpy(self.X_test[i]).float().to(self.device)
            attributions, _ = ig.attribute(sample_input.unsqueeze(0), baseline, return_convergence_delta=True)
            all_attributions.append(attributions.squeeze().cpu().detach().numpy())

        all_attributions = np.array(all_attributions)

        # 绘制热力图
        plt.figure(figsize=(14, 8))
        im = plt.imshow(all_attributions.T, aspect='auto', cmap='RdBu_r', interpolation='nearest')
        plt.colorbar(im, label='贡献度 (Integrated Gradients)')
        plt.xlabel('样本序号', fontsize=12)
        plt.ylabel('时间步 (距离预测日的天数)', fontsize=12)
        plt.title('Captum Integrated Gradients 贡献度热力图\n(红色=正向影响，蓝色=负向影响)', fontsize=14)

        # 设置y轴标签
        plt.yticks(range(self.seq_length), [f'第{i + 1}天前' for i in range(self.seq_length)])

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ Captum贡献度热力图已保存: {save_path}")

    def __init__(self, data_path, seq_length=7):
        self.data_path = data_path
        self.seq_length = seq_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler = StandardScaler()
        self.load_data()

        print("=" * 80)
        print("🧠 第四阶段B：LSTM深度学习建模")
        print(f"   设备: {self.device}")
        print(f"   序列长度: {seq_length}天")
        print("=" * 80)

    def load_data(self):
        """加载数据"""
        try:
            df = pd.read_feather(self.data_path)
            print(f"✅ 成功加载数据: {self.data_path}")

            # 使用温度序列
            self.temperature = df['target_high_temp'].values.reshape(-1, 1)
            print(f"   温度序列长度: {len(self.temperature)}")
            print(f"   温度范围: {self.temperature.min():.1f}°C ~ {self.temperature.max():.1f}°C")

        except Exception as e:
            print(f"❌ 加载失败: {e}")
            raise

    def prepare_sequences(self):
        """准备序列数据"""
        print("\n" + "=" * 80)
        print("📊 准备序列数据")
        print("=" * 80)

        # 标准化
        self.temperature_scaled = self.scaler.fit_transform(self.temperature)

        X, y = [], []
        for i in range(len(self.temperature_scaled) - self.seq_length):
            X.append(self.temperature_scaled[i:i + self.seq_length])
            y.append(self.temperature_scaled[i + self.seq_length])

        X = np.array(X)
        y = np.array(y)

        print(f"   输入形状 X: {X.shape}")
        print(f"   输出形状 y: {y.shape}")

        # 划分训练集和测试集 (80% 训练, 20% 测试)
        split_idx = int(len(X) * 0.8)

        self.X_train = X[:split_idx]
        self.y_train = y[:split_idx]
        self.X_test = X[split_idx:]
        self.y_test = y[split_idx:]

        print(f"   训练集: {self.X_train.shape[0]} 样本")
        print(f"   测试集: {self.X_test.shape[0]} 样本")

        return self

    def build_model(self):
        """构建LSTM模型 - 确保参数量≤50K"""
        print("\n" + "=" * 80)
        print("🏗️ 构建LSTM模型")
        print("=" * 80)

        self.model = LSTMPredictor(
            input_size=1,
            hidden_size=32,
            num_layers=1,  # 单层LSTM
            output_size=1,
            dropout=0.1
        ).to(self.device)

        # 参数量校验
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"   模型参数数量: {total_params:,}")

        if total_params <= 50000:
            print(f"   ✅ 参数量合格 (≤50K)")
        else:
            print(f"   ⚠️ 参数量超标，需要调整")

        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )

        return self

    def train(self, epochs=100, batch_size=32):
        """训练LSTM模型"""
        print("\n" + "=" * 80)
        print(f"🚀 训练LSTM模型 (epochs={epochs}, batch_size={batch_size})")
        print("=" * 80)

        # 转换为PyTorch张量
        X_train_tensor = torch.from_numpy(self.X_train).float().to(self.device)
        y_train_tensor = torch.from_numpy(self.y_train).float().to(self.device)
        X_test_tensor = torch.from_numpy(self.X_test).float().to(self.device)
        y_test_tensor = torch.from_numpy(self.y_test).float().to(self.device)

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        self.train_losses = []
        self.val_losses = []
        best_val_loss = float('inf')

        for epoch in range(epochs):
            # 训练
            self.model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                self.optimizer.zero_grad()
                outputs, _, _ = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)
            self.train_losses.append(train_loss)

            # 验证
            self.model.eval()
            with torch.no_grad():
                val_pred, _, _ = self.model(X_test_tensor)
                val_loss = self.criterion(val_pred, y_test_tensor).item()
                self.val_losses.append(val_loss)

            self.scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                os.makedirs('output', exist_ok=True)
                torch.save(self.model.state_dict(), 'output/best_lstm.pth')

            if (epoch + 1) % 20 == 0:
                print(f"   Epoch [{epoch + 1}/{epochs}] | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        print(f"\n✅ 训练完成！最佳验证损失: {best_val_loss:.6f}")
        self.model.load_state_dict(torch.load('output/best_lstm.pth'))

        return self

    def evaluate(self):
        """评估模型"""
        print("\n" + "=" * 80)
        print("📈 LSTM模型评估")
        print("=" * 80)

        self.model.eval()

        X_test_tensor = torch.from_numpy(self.X_test).float().to(self.device)
        with torch.no_grad():
            y_pred_scaled, _, _ = self.model(X_test_tensor)
            y_pred_scaled = y_pred_scaled.cpu().numpy()

        y_pred = self.scaler.inverse_transform(y_pred_scaled)
        y_true = self.scaler.inverse_transform(self.y_test)

        self.mae = mean_absolute_error(y_true, y_pred)
        self.rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        self.r2 = r2_score(y_true, y_pred)
        self.mape = mean_absolute_percentage_error(y_true, y_pred) * 100

        self.y_true = y_true.flatten()
        self.y_pred = y_pred.flatten()

        print(f"\n📊 测试集评估:")
        print(f"   MAE: {self.mae:.2f}°C")
        print(f"   RMSE: {self.rmse:.2f}°C")
        print(f"   R²: {self.r2:.4f}")
        print(f"   MAPE: {self.mape:.1f}%")

        return self

    def plot_loss_curve(self, save_path='output/lstm_loss_curve.png'):
        """绘制损失曲线"""
        plt.figure(figsize=(10, 5))
        plt.plot(self.train_losses, label='训练损失', color='blue', linewidth=2)
        plt.plot(self.val_losses, label='验证损失', color='red', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.title('LSTM训练损失曲线')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ 损失曲线已保存: {save_path}")

    def plot_heatmap(self, save_path='output/lstm_attention_heatmap.png'):
        """绘制注意力热力图 - 展示每个时间步的重要性"""
        print("\n" + "=" * 80)
        print("🔥 绘制LSTM注意力热力图")
        print("=" * 80)

        self.model.eval()

        # 选择一个测试样本
        sample_idx = 0
        sample_input = torch.from_numpy(self.X_test[sample_idx:sample_idx + 1]).float().to(self.device)

        with torch.no_grad():
            output, lstm_out, hidden = self.model(sample_input)

        # 提取LSTM输出作为注意力权重
        attention_weights = lstm_out[0, :, :].cpu().numpy()

        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(attention_weights.T, aspect='auto', cmap='YlOrRd')
        ax.set_xlabel('时间步', fontsize=12)
        ax.set_ylabel('隐藏状态维度', fontsize=12)
        ax.set_title(f'LSTM隐藏状态热力图 (时间步重要性分布)', fontsize=14)
        plt.colorbar(im, ax=ax, label='激活值')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ 热力图已保存: {save_path}")

    def predict_future(self, days=3):
        """预测未来N天"""
        print("\n" + "=" * 80)
        print(f"🔮 预测未来{days}天最高气温")
        print("=" * 80)

        recent_temp = self.temperature[-self.seq_length:].flatten()
        print(f"   最近{self.seq_length}天实际温度: {recent_temp}")

        recent_scaled = self.scaler.transform(recent_temp.reshape(-1, 1)).flatten()

        predictions = []
        current_sequence = list(recent_scaled)

        self.model.eval()

        for i in range(days):
            input_seq = np.array(current_sequence[-self.seq_length:]).reshape(1, self.seq_length, 1)
            input_tensor = torch.from_numpy(input_seq).float().to(self.device)

            with torch.no_grad():
                pred_scaled, _, _ = self.model(input_tensor)
                pred_scaled = pred_scaled.cpu().numpy()[0][0]

            predictions.append(pred_scaled)
            current_sequence.append(pred_scaled)

        predictions = self.scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

        print(f"\n   🔮 未来{days}天预测:")
        for i, pred in enumerate(predictions, 1):
            print(f"      第{i}天: {pred:.1f}°C")

        return predictions

    def shap_analysis(self):
        """SHAP分析 - 特征重要性排序"""
        print("\n" + "=" * 80)
        print("📊 SHAP特征重要性分析")
        print("=" * 80)

        try:
            import shap

            # 准备数据
            X_flat = self.X_test.reshape(self.X_test.shape[0], -1)

            # 定义预测函数
            def predict_fn(x):
                x_reshaped = x.reshape(-1, self.seq_length, 1)
                x_tensor = torch.from_numpy(x_reshaped).float().to(self.device)
                self.model.eval()
                with torch.no_grad():
                    pred, _, _ = self.model(x_tensor)
                return pred.cpu().numpy().flatten()

            # 计算SHAP值
            explainer = shap.KernelExplainer(predict_fn, X_flat[:100])
            shap_values = explainer.shap_values(X_flat[:100])

            # 绘制SHAP summary plot
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_flat[:100],
                              feature_names=[f'day_{i + 1}' for i in range(self.seq_length)],
                              show=False)
            plt.tight_layout()
            plt.savefig('output/shap_summary.png', dpi=150, bbox_inches='tight')
            plt.close()
            print(f"✅ SHAP特征重要性图已保存: output/shap_summary.png")

            # 计算平均重要性
            mean_importance = np.abs(shap_values).mean(axis=0)
            feature_names = [f'第{i + 1}天温度' for i in range(self.seq_length)]

            print("\n📊 特征重要性排序:")
            sorted_idx = np.argsort(mean_importance)[::-1]
            for i, idx in enumerate(sorted_idx):
                print(f"   {i + 1}. {feature_names[idx]}: {mean_importance[idx]:.4f}")

            return mean_importance, feature_names

        except Exception as e:
            print(f"⚠️ SHAP分析失败: {e}")
            print("   安装命令: pip install shap")
            return None, None

    def integrated_gradients_analysis(self):
        """Captum Integrated Gradients - 每个时间步贡献度"""
        print("\n" + "=" * 80)
        print("🎯 Captum Integrated Gradients - 时间步贡献度分析")
        print("=" * 80)

        try:
            from captum.attr import IntegratedGradients

            # 包装模型
            class WrappedModel(nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                def forward(self, x):
                    pred, _, _ = self.model(x.unsqueeze(1))
                    return pred.squeeze()

            wrapped_model = WrappedModel(self.model)
            wrapped_model.to(self.device)
            wrapped_model.eval()

            # 选择测试样本
            baseline = torch.zeros(1, self.seq_length).to(self.device)
            sample_input = torch.from_numpy(self.X_test[0]).float().to(self.device)

            # 计算Integrated Gradients
            ig = IntegratedGradients(wrapped_model)
            attributions, delta = ig.attribute(sample_input.unsqueeze(0), baseline,
                                               return_convergence_delta=True)

            attributions = attributions.squeeze().cpu().detach().numpy()

            print(f"\n📊 每个时间步对预测的贡献度:")
            print("-" * 50)
            for i, attr in enumerate(attributions):
                impact = "正向影响" if attr > 0 else "负向影响"
                print(f"   第{i + 1}天前: {attr:.4f} ({impact})")

            # 绘制贡献度图
            plt.figure(figsize=(10, 6))
            colors = ['green' if x > 0 else 'red' for x in attributions]
            bars = plt.bar(range(1, self.seq_length + 1), attributions, color=colors)
            plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            plt.xlabel('时间步 (距离预测日的天数)', fontsize=12)
            plt.ylabel('贡献度 (Integrated Gradients)', fontsize=12)
            plt.title('每个历史时间步对温度预测的贡献度', fontsize=14)

            # 添加数值标签
            for bar, val in zip(bars, attributions):
                plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01 * np.sign(val),
                         f'{val:.3f}', ha='center', va='bottom' if val > 0 else 'top', fontsize=9)

            plt.tight_layout()
            plt.savefig('output/integrated_gradients.png', dpi=150)
            plt.close()
            print(f"\n✅ 贡献度图已保存: output/integrated_gradients.png")

            return attributions

        except Exception as e:
            print(f"⚠️ Integrated Gradients分析失败: {e}")
            print("   安装命令: pip install captum")
            return None

    def generate_business_recommendations(self, predictions, shap_importance=None, ig_attributions=None):
        """生成业务建议"""
        print("\n" + "=" * 80)
        print("💡 业务建议报告")
        print("=" * 80)

        recommendations = []

        # 1. 基于预测结果的建议
        avg_pred = np.mean(predictions)
        if avg_pred >= 28:
            recommendations.append({
                'feature': '高温预警',
                'shap_value': None,
                'business_advice': '建议减少户外活动安排，增加防晒用品库存，提醒市民注意防暑降温'
            })
        elif avg_pred <= 5:
            recommendations.append({
                'feature': '低温预警',
                'shap_value': None,
                'business_advice': '建议增加保暖用品供应，提醒市民注意防寒保暖，减少户外作业'
            })

        # 2. 基于SHAP重要性的建议
        if shap_importance is not None:
            top_idx = np.argmax(shap_importance)
            top_day = top_idx + 1
            recommendations.append({
                'feature': f'第{top_day}天前温度',
                'shap_value': shap_importance[top_idx],
                'business_advice': f'建议重点关注预测前{top_day}天的实际温度变化，该特征对预测影响最大（SHAP值达{shap_importance[top_idx]:.4f}）'
            })

        # 3. 基于Integrated Gradients的建议
        if ig_attributions is not None:
            pos_indices = np.where(ig_attributions > 0)[0]
            neg_indices = np.where(ig_attributions < 0)[0]

            if len(pos_indices) > 0:
                most_positive = pos_indices[np.argmax(ig_attributions[pos_indices])]
                recommendations.append({
                    'feature': f'第{most_positive + 1}天前温度',
                    'shap_value': ig_attributions[most_positive],
                    'business_advice': f'当第{most_positive + 1}天前温度较高时，预测温度会显著上升（贡献度+{ig_attributions[most_positive]:.4f}），建议在该情况下提前做好高温应对准备'
                })

            if len(neg_indices) > 0:
                most_negative = neg_indices[np.argmin(ig_attributions[neg_indices])]
                recommendations.append({
                    'feature': f'第{most_negative + 1}天前温度',
                    'shap_value': ig_attributions[most_negative],
                    'business_advice': f'当第{most_negative + 1}天前温度较低时，预测温度会显著下降（贡献度{ig_attributions[most_negative]:.4f}），建议提前做好保暖准备'
                })

        # 打印建议
        print("\n📋 基于可解释性分析的业务建议:")
        print("-" * 60)
        for i, rec in enumerate(recommendations, 1):
            print(f"\n{i}. 【{rec['feature']}】")
            if rec['shap_value'] is not None:
                print(f"   影响程度: {rec['shap_value']:.4f}")
            print(f"   💡 建议: {rec['business_advice']}")

        # 保存建议
        with open('output/business_recommendations.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("业务建议报告\n")
            f.write("=" * 60 + "\n\n")
            for rec in recommendations:
                f.write(f"【{rec['feature']}】\n")
                if rec['shap_value'] is not None:
                    f.write(f"影响程度: {rec['shap_value']:.4f}\n")
                f.write(f"建议: {rec['business_advice']}\n\n")

        print(f"\n✅ 业务建议已保存: output/business_recommendations.txt")

        return recommendations

    def plot_predictions(self, save_path='output/lstm_predictions.png'):
        """绘制预测对比图"""
        plt.figure(figsize=(12, 6))

        # 取最后200个测试样本
        n_show = min(200, len(self.y_true))
        plt.plot(self.y_true[-n_show:], label='真实值', color='blue', alpha=0.7)
        plt.plot(self.y_pred[-n_show:], label='预测值', color='red', alpha=0.7, linestyle='--')
        plt.xlabel('样本序号')
        plt.ylabel('温度 (°C)')
        plt.title(f'LSTM预测对比 (MAE={self.mae:.2f}°C, R²={self.r2:.4f})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ 预测对比图已保存: {save_path}")

    def save_results(self):
        """保存结果"""
        os.makedirs('output', exist_ok=True)

        results = pd.DataFrame([{
            '模型': 'LSTM',
            '序列长度': self.seq_length,
            '参数量': sum(p.numel() for p in self.model.parameters()),
            'MAE': self.mae,
            'RMSE': self.rmse,
            'R2': self.r2,
            'MAPE': self.mape
        }])
        results.to_csv('output/lstm_results.csv', index=False, encoding='utf-8-sig')
        print(f"✅ 结果已保存: output/lstm_results.csv")

    def run(self):
        """运行完整流程"""
        self.prepare_sequences()
        self.build_model()
        self.train(epochs=80, batch_size=32)
        self.evaluate()

        # 绘制结果
        self.plot_loss_curve()
        self.plot_heatmap()
        self.plot_predictions()

        # ========== 新增 ==========
        self.plot_interactive_time_series()  # 交互式双线图
        self.plot_pca_clustering()  # PCA聚类图
        # =========================

        # 可解释性分析
        shap_importance, feature_names = self.shap_analysis()
        ig_attributions = self.integrated_gradients_analysis()

        # ========== 新增 ==========
        if ig_attributions is not None:
            self.plot_captum_heatmap(ig_attributions)  # Captum热力图
        # =========================

        # 预测未来3天
        predictions = self.predict_future(days=3)

        # 生成业务建议
        self.generate_business_recommendations(predictions, shap_importance, ig_attributions)

        # 保存结果
        self.save_results()

        print("\n" + "=" * 80)
        print("✅ 第四阶段B完成！")
        print("=" * 80)
        print("\n📁 输出文件:")
        print("   - output/lstm_loss_curve.png            (损失曲线)")
        print("   - output/lstm_attention_heatmap.png     (热力图)")
        print("   - output/lstm_predictions.png           (预测对比图)")
        print("   - output/lstm_interactive.html          (交互式双线图)")  # 新增
        print("   - output/lstm_pca_clustering.png        (PCA聚类图)")  # 新增
        print("   - output/captum_heatmap.png             (Captum热力图)")  # 新增
        print("   - output/shap_summary.png               (SHAP特征重要性)")
        print("   - output/integrated_gradients.png       (时间步贡献度)")
        print("   - output/business_recommendations.txt   (业务建议)")
        print("   - output/lstm_results.csv               (评估结果)")

        return predictions


def main():
    data_path = "output/feature_matrix.feather"

    if not os.path.exists(data_path):
        data_path = "D:\\1\\output\\feature_matrix.feather"

    if not os.path.exists(data_path):
        print(f"❌ 文件不存在: {data_path}")
        return

    lstm = LSTMModel(data_path, seq_length=7)
    predictions = lstm.run()

    print(f"\n🎯 最终预测: {predictions[0]:.1f}°C, {predictions[1]:.1f}°C, {predictions[2]:.1f}°C")


if __name__ == "__main__":
    main()