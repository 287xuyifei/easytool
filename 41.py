#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第四阶段A：机器学习建模（Scikit-learn）+ 可解释性分析
功能: 随机森林、SVM 模型训练与对比 + SHAP特征重要性 + 业务建议
要求: k=5交叉验证、对比≥2算法、手动调参、可解释性报告
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import plotly.express as px
import plotly.graph_objects as go
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)


class MLModels:
    """机器学习模型类 + 可解释性分析"""

    def __init__(self, data_path):
        self.data_path = data_path
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.results = {}
        self.load_data()

        print("=" * 80)
        print("🤖 第四阶段A：机器学习建模 + 可解释性分析")
        print("=" * 80)

    def load_data(self):
        """加载特征矩阵"""
        try:
            df = pd.read_feather(self.data_path)
            print(f"✅ 成功加载数据: {self.data_path}")
            print(f"   数据形状: {df.shape}")

            self.y = df['target_high_temp'].copy()
            self.X = df.drop('target_high_temp', axis=1).copy()

            print(f"   特征数: {self.X.shape[1]}")
            print(f"   样本数: {self.X.shape[0]}")
            print(f"   特征列表: {list(self.X.columns)}")

        except Exception as e:
            print(f"❌ 加载失败: {e}")
            raise

    def split_data(self, test_size=0.2):
        """划分训练集和测试集"""
        print("\n" + "=" * 80)
        print("📊 数据划分")
        print("=" * 80)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42, shuffle=True
        )

        print(f"   训练集: {self.X_train.shape[0]} 样本")
        print(f"   测试集: {self.X_test.shape[0]} 样本")

        return self

    def train_random_forest(self):
        """随机森林 - 手动调参，观察n_estimators从50到200的OOB误差变化"""
        print("\n" + "=" * 80)
        print("🌲 1. 随机森林模型 (Random Forest)")
        print("=" * 80)

        n_estimators_list = [50, 80, 100, 120, 150, 180, 200]
        oob_scores = []

        print("\n📊 手动调参 - n_estimators 从50到200:")
        print("-" * 50)

        for n in n_estimators_list:
            rf = RandomForestRegressor(
                n_estimators=n, max_depth=10, min_samples_split=5,
                min_samples_leaf=2, oob_score=True, random_state=42, n_jobs=-1
            )
            rf.fit(self.X_train, self.y_train)
            oob_scores.append(rf.oob_score_)
            print(f"   n={n:3d}: OOB R²={rf.oob_score_:.4f}")

        best_n = n_estimators_list[np.argmax(oob_scores)]
        print(f"\n✅ 最佳 n_estimators: {best_n} (OOB R²={max(oob_scores):.4f})")

        self.rf_model = RandomForestRegressor(
            n_estimators=best_n, max_depth=10, min_samples_split=5,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )

        print(f"\n📊 k=5 交叉验证:")
        cv_scores = cross_val_score(self.rf_model, self.X_train, self.y_train, cv=5, scoring='r2')
        print(f"   各折 R²: {cv_scores}")
        print(f"   平均 R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

        self.rf_model.fit(self.X_train, self.y_train)
        y_pred = self.rf_model.predict(self.X_test)

        self.results['Random Forest'] = {
            'mae': mean_absolute_error(self.y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(self.y_test, y_pred)),
            'r2': r2_score(self.y_test, y_pred),
            'mape': mean_absolute_percentage_error(self.y_test, y_pred) * 100,
            'y_pred': y_pred,
            'params': {'n_estimators': best_n}
        }

        print(f"\n📈 测试集评估:")
        print(f"   MAE: {self.results['Random Forest']['mae']:.2f}°C")
        print(f"   R²: {self.results['Random Forest']['r2']:.4f}")

        return self

    def train_svm(self):
        """SVM模型"""
        print("\n" + "=" * 80)
        print("📐 2. 支持向量机模型 (SVR)")
        print("=" * 80)

        C_list = [0.1, 1, 5, 10]
        epsilon_list = [0.05, 0.1, 0.2]

        best_score = -np.inf
        best_params = {'C': 5, 'epsilon': 0.1}

        print("\n📊 手动调参 - 观察 C 和 epsilon 影响:")
        print("-" * 50)

        for C in C_list:
            for epsilon in epsilon_list:
                svm = SVR(C=C, epsilon=epsilon, kernel='rbf')
                cv_scores = cross_val_score(svm, self.X_train, self.y_train, cv=3, scoring='r2')
                mean_score = cv_scores.mean()
                print(f"   C={C:.1f}, epsilon={epsilon:.2f}: 平均 R²={mean_score:.4f}")
                if mean_score > best_score:
                    best_score = mean_score
                    best_params = {'C': C, 'epsilon': epsilon}

        print(f"\n✅ 最佳参数: C={best_params['C']:.1f}, epsilon={best_params['epsilon']:.2f}")

        self.svm_model = SVR(C=best_params['C'], epsilon=best_params['epsilon'], kernel='rbf')

        print(f"\n📊 k=5 交叉验证:")
        cv_scores = cross_val_score(self.svm_model, self.X_train, self.y_train, cv=5, scoring='r2')
        print(f"   各折 R²: {cv_scores}")
        print(f"   平均 R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

        self.svm_model.fit(self.X_train, self.y_train)
        y_pred = self.svm_model.predict(self.X_test)

        self.results['SVM'] = {
            'mae': mean_absolute_error(self.y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(self.y_test, y_pred)),
            'r2': r2_score(self.y_test, y_pred),
            'mape': mean_absolute_percentage_error(self.y_test, y_pred) * 100,
            'y_pred': y_pred,
            'params': best_params
        }

        print(f"\n📈 测试集评估:")
        print(f"   MAE: {self.results['SVM']['mae']:.2f}°C")
        print(f"   R²: {self.results['SVM']['r2']:.4f}")

        return self

    def shap_analysis(self):
        """SHAP特征重要性分析"""
        print("\n" + "=" * 80)
        print("📊 SHAP特征重要性分析")
        print("=" * 80)

        try:
            import shap

            # 使用随机森林进行SHAP分析
            explainer = shap.TreeExplainer(self.rf_model)
            shap_values = explainer.shap_values(self.X_test)

            # 绘制SHAP summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, self.X_test, feature_names=self.X.columns, show=False)
            plt.tight_layout()
            plt.savefig('output/shap_summary_plot.png', dpi=150, bbox_inches='tight')
            plt.close()
            print(f"✅ SHAP特征重要性图已保存: output/shap_summary_plot.png")

            # 计算平均绝对SHAP值
            mean_shap = np.abs(shap_values).mean(axis=0)
            feature_importance = pd.DataFrame({
                '特征': self.X.columns,
                'SHAP值': mean_shap
            }).sort_values('SHAP值', ascending=False)

            print("\n📊 特征重要性排序（SHAP）:")
            for i, row in feature_importance.head(10).iterrows():
                print(f"   {row['特征']}: {row['SHAP值']:.4f}")

            return shap_values, feature_importance

        except Exception as e:
            print(f"⚠️ SHAP分析失败: {e}")
            print("   安装命令: pip install shap")
            return None, None

    def plot_interactive_time_series(self, save_path='output/interactive_time_series.html'):
        """交互式时间序列图 - 双线（真实/预测）"""
        print("\n" + "=" * 80)
        print("📈 绘制交互式时间序列图")
        print("=" * 80)

        # 创建时间索引
        time_idx = np.arange(len(self.y_test))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=time_idx, y=self.y_test,
            mode='lines', name='真实温度',
            line=dict(color='blue', width=2),
            hovertemplate='样本: %{x}<br>真实温度: %{y:.1f}°C<extra></extra>'
        ))
        fig.add_trace(go.Scatter(
            x=time_idx, y=self.results['Random Forest']['y_pred'],
            mode='lines', name='预测温度',
            line=dict(color='red', width=2, dash='dash'),
            hovertemplate='样本: %{x}<br>预测温度: %{y:.1f}°C<extra></extra>'
        ))

        fig.update_layout(
            title='随机森林预测结果对比（真实值 vs 预测值）',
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

    def plot_pca_clustering(self, save_path='output/pca_clustering.png'):
        """PCA降维聚类图"""
        print("\n" + "=" * 80)
        print("🎨 绘制PCA降维聚类图")
        print("=" * 80)

        # PCA降维到2维
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(self.X_test)

        # 使用预测误差作为颜色
        errors = np.abs(self.y_test - self.results['Random Forest']['y_pred'])

        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=errors, cmap='RdYlGn_r',
                              alpha=0.6, s=50, edgecolors='k', linewidth=0.5)
        plt.colorbar(scatter, label='预测误差 (°C)')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
        plt.title('PCA降维聚类图（颜色表示预测误差）')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ PCA聚类图已保存: {save_path}")

    def generate_business_recommendations(self, feature_importance, shap_values=None):
        """生成业务建议"""
        print("\n" + "=" * 80)
        print("💡 业务建议报告")
        print("=" * 80)

        recommendations = []

        if feature_importance is not None:
            top_features = feature_importance.head(3)
            for i, row in top_features.iterrows():
                feature_name = row['特征']
                shap_val = row['SHAP值']

                if 'temp' in feature_name.lower():
                    recommendations.append({
                        'feature': feature_name,
                        'shap_value': shap_val,
                        'business_advice': f'【{feature_name}】对温度预测影响最大（SHAP值={shap_val:.4f}），'
                                           f'建议在日常监测中重点关注该指标的变化趋势'
                    })
                elif 'weather' in feature_name.lower():
                    recommendations.append({
                        'feature': feature_name,
                        'shap_value': shap_val,
                        'business_advice': f'【{feature_name}】对预测有显著影响（SHAP值={shap_val:.4f}），'
                                           f'建议在天气预报更新时重新校准预测模型'
                    })
                else:
                    recommendations.append({
                        'feature': feature_name,
                        'shap_value': shap_val,
                        'business_advice': f'【{feature_name}】是重要预测因子（SHAP值={shap_val:.4f}），'
                                           f'建议将此特征纳入日常监测体系'
                    })

        # 基于模型性能的建议
        best_model = min(self.results.items(), key=lambda x: x[1]['mae'])
        recommendations.append({
            'feature': '模型选择',
            'shap_value': None,
            'business_advice': f'当前最佳模型为{best_model[0]}（MAE={best_model[1]["mae"]:.2f}°C），'
                               f'建议在日常预测中使用该模型，预计误差在{best_model[1]["mae"]:.1f}°C以内'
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
        os.makedirs('output', exist_ok=True)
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

    def plot_feature_importance(self, save_path='output/feature_importance.png'):
        """绘制特征重要性图（基于随机森林）"""
        print("\n" + "=" * 80)
        print("📊 绘制特征重要性图")
        print("=" * 80)

        importance = pd.DataFrame({
            'feature': self.X.columns,
            'importance': self.rf_model.feature_importances_
        }).sort_values('importance', ascending=True)

        plt.figure(figsize=(10, 8))
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(importance)))
        bars = plt.barh(importance['feature'], importance['importance'], color=colors)
        plt.xlabel('特征重要性', fontsize=12)
        plt.ylabel('特征名称', fontsize=12)
        plt.title('随机森林特征重要性排序', fontsize=14)

        for bar, val in zip(bars, importance['importance']):
            plt.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                     f'{val:.4f}', va='center', fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ 特征重要性图已保存: {save_path}")

    def compare_models(self):
        """对比所有模型"""
        print("\n" + "=" * 80)
        print("📊 模型对比总结")
        print("=" * 80)

        comparison = []
        for name, result in self.results.items():
            if result is not None:
                comparison.append({
                    '模型': name,
                    'MAE(°C)': f"{result['mae']:.2f}",
                    'RMSE(°C)': f"{result['rmse']:.2f}",
                    'R²': f"{result['r2']:.4f}",
                    'MAPE(%)': f"{result['mape']:.1f}"
                })

        comparison_df = pd.DataFrame(comparison)
        print("\n" + comparison_df.to_string(index=False))

        best = min([(n, r['mae']) for n, r in self.results.items() if r is not None], key=lambda x: x[1])
        print(f"\n🏆 最佳模型（按MAE）: {best[0]} (MAE={best[1]:.2f}°C)")

        return comparison_df

    def plot_results(self, save_path='output/ml_comparison.png'):
        """绘制对比图"""
        os.makedirs('output', exist_ok=True)

        valid = [(n, r) for n, r in self.results.items() if r is not None]
        names = [v[0] for v in valid]
        maes = [v[1]['mae'] for v in valid]
        r2s = [v[1]['r2'] for v in valid]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        bars = axes[0].bar(names, maes, color=['skyblue', 'salmon'])
        axes[0].set_title('MAE对比 (°C)')
        axes[0].set_ylabel('MAE (°C)')
        for bar, v in zip(bars, maes):
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.1, f'{v:.2f}', ha='center')

        bars = axes[1].bar(names, r2s, color=['skyblue', 'salmon'])
        axes[1].set_title('R²对比')
        axes[1].set_ylabel('R²')
        axes[1].axhline(y=0, color='gray', linestyle='--')
        for bar, v in zip(bars, r2s):
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.01, f'{v:.3f}', ha='center')

        rf_pred = self.results['Random Forest']['y_pred']
        axes[2].scatter(self.y_test, rf_pred, alpha=0.5, edgecolors='k')
        axes[2].plot([self.y_test.min(), self.y_test.max()],
                     [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        axes[2].set_xlabel('真实温度 (°C)')
        axes[2].set_ylabel('预测温度 (°C)')
        axes[2].set_title('随机森林: 预测 vs 真实')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ 对比图已保存: {save_path}")

    def plot_oob_curve(self, save_path='output/rf_oob_curve.png'):
        """绘制OOB误差变化曲线"""
        n_estimators_list = [50, 80, 100, 120, 150, 180, 200]
        oob_scores = []

        for n in n_estimators_list:
            rf = RandomForestRegressor(
                n_estimators=n, max_depth=10, min_samples_split=5,
                min_samples_leaf=2, oob_score=True, random_state=42, n_jobs=-1
            )
            rf.fit(self.X_train, self.y_train)
            oob_scores.append(rf.oob_score_)

        plt.figure(figsize=(10, 6))
        plt.plot(n_estimators_list, oob_scores, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('n_estimators (决策树数量)', fontsize=12)
        plt.ylabel('OOB R²', fontsize=12)
        plt.title('随机森林手动调参: n_estimators 对 OOB 误差的影响', fontsize=14)
        plt.grid(True, alpha=0.3)

        best_n = n_estimators_list[np.argmax(oob_scores)]
        best_score = max(oob_scores)
        plt.plot(best_n, best_score, 'r*', markersize=15, label=f'最佳: n={best_n}, R²={best_score:.4f}')
        plt.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ OOB误差曲线已保存: {save_path}")

    def predict_future(self, days=3):
        """使用最佳模型预测未来3天"""
        print("\n" + "=" * 80)
        print(f"🔮 未来{days}天最高气温预测")
        print("=" * 80)

        latest_features = self.X.iloc[-1:].copy()
        predictions = []

        for i in range(days):
            pred = self.rf_model.predict(latest_features)[0]
            predictions.append(pred)

        print(f"\n   第1天: {predictions[0]:.1f}°C")
        if days >= 2:
            print(f"   第2天: {predictions[1]:.1f}°C")
        if days >= 3:
            print(f"   第3天: {predictions[2]:.1f}°C")

        return predictions

    def save_results(self):
        """保存结果"""
        os.makedirs('output', exist_ok=True)

        comparison = []
        for name, result in self.results.items():
            if result is not None:
                comparison.append({
                    '模型': name,
                    'MAE': result['mae'],
                    'RMSE': result['rmse'],
                    'R2': result['r2'],
                    'MAPE': result['mape'],
                    '参数': str(result.get('params', {}))
                })

        pd.DataFrame(comparison).to_csv('output/ml_results.csv', index=False, encoding='utf-8-sig')
        print(f"\n✅ 结果已保存: output/ml_results.csv")

    def generate_life_suggestions(self, predictions):
        """生成生活建议"""
        print("\n" + "=" * 80)
        print("👔 生活建议（穿衣 + 出行）")
        print("=" * 80)

        for day, temp in enumerate(predictions, 1):
            day_name = "明天" if day == 1 else "后天" if day == 2 else f"{day}天后"

            if temp >= 30:
                clothing = "👕 短袖、短裤、防晒衣、遮阳帽"
                detail = f"高温{temp:.0f}°C，注意防暑防晒"
                activity = "🏖️ 适合海边、游泳，避免正午外出"
            elif temp >= 25:
                clothing = "👚 短袖、薄外套、裙子"
                detail = f"温暖{temp:.0f}°C，舒适宜人"
                activity = "🚶 适合户外活动、散步、骑行"
            elif temp >= 20:
                clothing = "🧥 长袖、薄外套、牛仔裤"
                detail = f"凉爽{temp:.0f}°C，体感舒适"
                activity = "🏃 适合晨跑、登山、郊游"
            elif temp >= 15:
                clothing = "🧥 夹克、卫衣、长裤"
                detail = f"微凉{temp:.0f}°C，注意添衣"
                activity = "🍂 适合室内活动，外出建议穿外套"
            elif temp >= 10:
                clothing = "🧣 风衣、毛衣、薄围巾"
                detail = f"较冷{temp:.0f}°C，注意保暖"
                activity = "🏠 适合室内活动，外出需保暖"
            else:
                clothing = "🧤 羽绒服、帽子、手套、围巾"
                detail = f"寒冷{temp:.0f}°C，注意防寒"
                activity = "🏠 减少外出，注意防寒保暖"

            print(f"\n📅 {day_name}（{temp:.0f}°C）")
            print(f"   👕 穿衣: {clothing}")
            print(f"   📍 出行: {activity}")
            print(f"   💡 提示: {detail}")

    def run(self):
        """运行完整流程"""
        self.split_data()
        self.train_random_forest()
        self.train_svm()
        self.compare_models()

        # 可视化
        self.plot_results()
        self.plot_oob_curve()
        self.plot_feature_importance()
        self.plot_interactive_time_series()
        self.plot_pca_clustering()

        # 可解释性分析
        shap_values, feature_importance = self.shap_analysis()

        # 业务建议
        self.generate_business_recommendations(feature_importance, shap_values)

        self.save_results()

        predictions = self.predict_future(days=3)
        self.generate_life_suggestions(predictions)

        print("\n" + "=" * 80)
        print("✅ 第四阶段A完成！")
        print("=" * 80)
        print("\n📁 输出文件:")
        print("   - output/shap_summary_plot.png          (SHAP特征重要性图)")
        print("   - output/feature_importance.png         (随机森林特征重要性)")
        print("   - output/interactive_time_series.html   (交互式时间序列图)")
        print("   - output/pca_clustering.png             (PCA聚类图)")
        print("   - output/ml_comparison.png              (模型对比图)")
        print("   - output/rf_oob_curve.png               (OOB误差曲线)")
        print("   - output/business_recommendations.txt   (业务建议)")
        print("   - output/ml_results.csv                 (评估结果)")

        return self.results, predictions


def main():
    data_path = "output/feature_matrix.feather"

    if not os.path.exists(data_path):
        data_path = "D:\\1\\output\\feature_matrix.feather"

    if not os.path.exists(data_path):
        print(f"❌ 文件不存在: {data_path}")
        return

    ml = MLModels(data_path)
    results, predictions = ml.run()

    print(f"\n🎯 最终预测: {predictions[0]:.1f}°C, {predictions[1]:.1f}°C, {predictions[2]:.1f}°C")


if __name__ == "__main__":
    main()