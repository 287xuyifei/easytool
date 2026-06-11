#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第三阶段：特征跃迁 - 人工构造有意义特征
数据来源: output/cleaned_weather_data.feather (第二阶段清洗后的数据)
功能: 时序特征、滞后特征、周期特征、交叉特征、文本特征、自定义特征
"""

import os
import pandas as pd
import numpy as np
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')


class FeatureEngineering:
    """特征工程类 - 人工构造特征"""

    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.feature_names = []
        self.load_data()

        print("=" * 80)
        print("🚀 第三阶段：特征跃迁")
        print("=" * 80)

    def load_data(self):
        """加载第二阶段清洗后的数据"""
        try:
            self.df = pd.read_feather(self.data_path)
            print(f"✅ 成功加载数据: {self.data_path}")
            print(f"   数据形状: {self.df.shape}")
            print(f"   列名: {list(self.df.columns)}")
        except Exception as e:
            print(f"❌ 加载失败: {e}")
            raise

    def create_temporal_features(self):
        """时序特征 - 滑动窗口统计"""
        print("\n" + "=" * 80)
        print("📈 1. 时序特征构造（滑动窗口）")
        print("=" * 80)

        self.df = self.df.sort_values('date')

        # 滑动平均
        for window in [3, 7, 14]:
            self.df[f'high_temp_ma{window}'] = self.df['high_temp'].rolling(window=window, min_periods=1).mean()
            self.df[f'low_temp_ma{window}'] = self.df['low_temp'].rolling(window=window, min_periods=1).mean()
            print(f"  ✅ 添加 {window}日移动平均")
            self.feature_names.extend([f'high_temp_ma{window}', f'low_temp_ma{window}'])

        # 温度变化率（处理除零和无穷大）
        self.df['temp_change_rate'] = self.df['high_temp'].pct_change() * 100
        self.df['temp_change_rate'] = self.df['temp_change_rate'].replace([np.inf, -np.inf], np.nan)
        self.df['temp_change_rate'] = self.df['temp_change_rate'].fillna(0)
        print(f"  ✅ 添加温度变化率")
        self.feature_names.append('temp_change_rate')

        # 日温差
        self.df['daily_range'] = self.df['high_temp'] - self.df['low_temp']
        print(f"  ✅ 添加日温差")
        self.feature_names.append('daily_range')

        return self

    def create_lag_features(self):
        """滞后特征 - 历史值作为特征"""
        print("\n" + "=" * 80)
        print("⏪ 2. 滞后特征构造")
        print("=" * 80)

        for lag in [1, 2, 3, 7]:
            self.df[f'high_temp_lag{lag}'] = self.df['high_temp'].shift(lag)
            self.df[f'low_temp_lag{lag}'] = self.df['low_temp'].shift(lag)
            print(f"  ✅ 添加滞后{lag}天")
            self.feature_names.extend([f'high_temp_lag{lag}', f'low_temp_lag{lag}'])

        return self

    def create_cyclic_features(self):
        """周期特征 - 时间周期性编码"""
        print("\n" + "=" * 80)
        print("🔄 3. 周期特征构造")
        print("=" * 80)

        # 月份周期
        self.df['month_sin'] = np.sin(2 * np.pi * self.df['month'] / 12)
        self.df['month_cos'] = np.cos(2 * np.pi * self.df['month'] / 12)
        print(f"  ✅ 添加月份周期")
        self.feature_names.extend(['month_sin', 'month_cos'])

        # 季节周期
        self.df['season_sin'] = np.sin(2 * np.pi * self.df['season'] / 4)
        self.df['season_cos'] = np.cos(2 * np.pi * self.df['season'] / 4)
        print(f"  ✅ 添加季节周期")
        self.feature_names.extend(['season_sin', 'season_cos'])

        # 星期周期
        self.df['weekday_sin'] = np.sin(2 * np.pi * self.df['weekday'] / 7)
        self.df['weekday_cos'] = np.cos(2 * np.pi * self.df['weekday'] / 7)
        print(f"  ✅ 添加星期周期")
        self.feature_names.extend(['weekday_sin', 'weekday_cos'])

        return self

    def create_cross_features(self):
        """交叉特征 - 业务理解驱动的组合特征"""
        print("\n" + "=" * 80)
        print("🔀 4. 交叉特征构造（业务理解）")
        print("=" * 80)

        # 体感温度
        weather_penalty = {'晴': 0, '多云': -1, '阴': -2, '雨': -3, '雪': -4}
        self.df['weather_penalty'] = self.df['weather'].map(weather_penalty).fillna(-1)
        self.df['feels_like'] = (self.df['high_temp'] + self.df['low_temp']) / 2 + self.df['weather_penalty']
        print(f"  ✅ 添加体感温度")
        self.feature_names.append('feels_like')

        # 极端温度标记
        self.df['is_extreme_hot'] = (self.df['high_temp'] > 35).astype(int)
        self.df['is_extreme_cold'] = (self.df['low_temp'] < -10).astype(int)
        print(f"  ✅ 添加极端温度标记")
        self.feature_names.extend(['is_extreme_hot', 'is_extreme_cold'])

        # 舒适度指数
        self.df['comfort_index'] = 100 - abs(self.df['high_temp'] - 22.5) * 4
        self.df['comfort_index'] = self.df['comfort_index'].clip(0, 100)
        print(f"  ✅ 添加舒适度指数")
        self.feature_names.append('comfort_index')

        # 温差等级（先填充NaN再转换）
        self.df['temp_range_level'] = pd.cut(self.df['daily_range'],
                                             bins=[0, 5, 10, 15, 100],
                                             labels=[0, 1, 2, 3])
        self.df['temp_range_level'] = self.df['temp_range_level'].fillna(0).astype(int)
        print(f"  ✅ 添加温差等级")
        self.feature_names.append('temp_range_level')

        return self

    def create_text_features(self):
        """文本特征 - TF-IDF加权情感分"""
        print("\n" + "=" * 80)
        print("📝 5. 文本特征构造（TF-IDF + 情感分）")
        print("=" * 80)

        # 情感词典
        sentiment_dict = {'晴': 2, '多云': 1, '阴': -1, '雨': -2, '雪': -1}

        # 基础情感得分
        self.df['sentiment_base'] = self.df['weather'].map(sentiment_dict).fillna(0)
        print(f"  ✅ 添加基础情感分")
        self.feature_names.append('sentiment_base')

        # 分词
        def segment_text(text):
            words = jieba.lcut(str(text))
            return ' '.join(words)

        self.df['weather_seg'] = self.df['weather'].apply(segment_text)

        # TF-IDF向量化
        tfidf = TfidfVectorizer(max_features=5, token_pattern=r'(?u)\b\w+\b')
        tfidf_matrix = tfidf.fit_transform(self.df['weather_seg'])

        # 获取特征名
        tfidf_features = tfidf.get_feature_names_out()
        for i, name in enumerate(tfidf_features):
            self.df[f'tfidf_{name}'] = tfidf_matrix[:, i].toarray().flatten()
            self.feature_names.append(f'tfidf_{name}')

        # 加权情感分
        for i, name in enumerate(tfidf_features):
            word_sentiment = sentiment_dict.get(name, 0)
            self.df[f'weighted_sentiment_{name}'] = self.df[f'tfidf_{name}'] * word_sentiment
            self.feature_names.append(f'weighted_sentiment_{name}')

        # 综合情感分
        sentiment_cols = [f'weighted_sentiment_{name}' for name in tfidf_features]
        self.df['weighted_sentiment_total'] = self.df[sentiment_cols].sum(axis=1) + self.df['sentiment_base']
        print(f"  ✅ 添加综合情感分")
        self.feature_names.append('weighted_sentiment_total')

        return self

    def create_custom_features(self):
        """自定义业务特征 - 青岛本地化"""
        print("\n" + "=" * 80)
        print("🎯 6. 自定义业务特征（青岛本地化）")
        print("=" * 80)

        # 海风效应（夏季降温）
        self.df['sea_breeze_effect'] = 0
        summer_months = [6, 7, 8, 9]
        mask = (self.df['month'].isin(summer_months)) & (self.df['high_temp'] > 25)
        self.df.loc[mask, 'sea_breeze_effect'] = -2
        print(f"  ✅ 添加海风效应")
        self.feature_names.append('sea_breeze_effect')

        # 舒适度标记
        self.df['is_comfortable'] = ((self.df['daily_range'] < 10) &
                                     (self.df['high_temp'].between(15, 28))).astype(int)
        print(f"  ✅ 添加舒适度标记")
        self.feature_names.append('is_comfortable')

        # 雨天标记
        self.df['is_rainy'] = self.df['weather'].str.contains('雨').astype(int)
        print(f"  ✅ 添加雨天标记")
        self.feature_names.append('is_rainy')

        return self

    def scale_features(self, method='standard'):
        """特征缩放 - 统一量纲"""
        print("\n" + "=" * 80)
        print(f"📏 7. 特征缩放 (方法: {method})")
        print("=" * 80)

        # 需要缩放的特征
        numeric_features = ['high_temp_ma7', 'feels_like', 'comfort_index',
                            'weighted_sentiment_total', 'temp_change_rate']

        existing_features = [f for f in numeric_features if f in self.df.columns]

        if len(existing_features) > 0:
            # 处理无穷大和缺失值
            for col in existing_features:
                self.df[col] = self.df[col].replace([np.inf, -np.inf], np.nan)
                median_val = self.df[col].median()
                if pd.isna(median_val):
                    median_val = 0
                self.df[col] = self.df[col].fillna(median_val)
                print(f"  ✅ 处理 {col} 异常值")

            # 标准化
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(self.df[existing_features])

            for i, col in enumerate(existing_features):
                self.df[f'{col}_scaled'] = scaled_data[:, i]
                print(f"  ✅ {col} → {col}_scaled")
                self.feature_names.append(f'{col}_scaled')

        return self

    def build_feature_matrix(self):
        """构建最终特征矩阵"""
        print("\n" + "=" * 80)
        print("🎯 8. 构建特征矩阵")
        print("=" * 80)

        # 删除NaN行
        before = len(self.df)
        self.df = self.df.dropna()
        after = len(self.df)
        print(f"  ⚠️ 删除NaN行: {before} → {after}")

        # 目标变量
        target = 'high_temp'

        # 最终特征列表（控制在合理数量）
        final_features = [
            'high_temp_ma7', 'high_temp_ma14',
            'high_temp_lag1', 'high_temp_lag2',
            'month_sin', 'month_cos',
            'feels_like', 'daily_range', 'comfort_index',
            'weighted_sentiment_total',
            'sea_breeze_effect', 'is_comfortable',
            'low_temp', 'weather_code'
        ]

        # 只保留存在的特征
        final_features = [f for f in final_features if f in self.df.columns]

        X = self.df[final_features].copy()
        y = self.df[target].copy()

        # 填充剩余的NaN
        X = X.fillna(X.median())

        print(f"\n📊 特征矩阵信息:")
        print(f"  样本数: {X.shape[0]}")
        print(f"  特征数: {X.shape[1]}")
        print(f"  参数量: {X.shape[0] * X.shape[1]}")
        print(f"\n  特征列表:")
        for i, col in enumerate(final_features, 1):
            print(f"    {i:2d}. {col}")

        return X, y

    def save_features(self, X, y, output_dir='output'):
        """保存特征矩阵"""
        os.makedirs(output_dir, exist_ok=True)

        # 合并特征和目标
        result_df = X.copy()
        result_df['target_high_temp'] = y

        # 保存CSV
        csv_path = f'{output_dir}/feature_matrix.csv'
        result_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"\n✅ 特征矩阵已保存: {csv_path}")

        # 保存Feather
        feather_path = f'{output_dir}/feature_matrix.feather'
        result_df.to_feather(feather_path)
        print(f"✅ 特征矩阵已保存: {feather_path}")

        return csv_path

    def run(self):
        """运行完整的特征工程流程"""
        print("\n原始数据信息:")
        print(f"  形状: {self.df.shape}")
        print(f"  日期范围: {self.df['date'].min()} ~ {self.df['date'].max()}")

        # 执行特征构造
        (self.create_temporal_features()
         .create_lag_features()
         .create_cyclic_features()
         .create_cross_features()
         .create_text_features()
         .create_custom_features()
         .scale_features())

        # 构建特征矩阵
        X, y = self.build_feature_matrix()

        # 保存
        self.save_features(X, y)

        print("\n" + "=" * 80)
        print("✅ 第三阶段完成！")
        print("=" * 80)
        print("\n输出文件:")
        print("  - output/feature_matrix.csv")
        print("  - output/feature_matrix.feather")

        return X, y


def main():
    # 数据路径（第二阶段的输出）
    data_path = "output/cleaned_weather_data.feather"

    if not os.path.exists(data_path):
        data_path = "D:\\1\\output\\cleaned_weather_data.feather"

    if not os.path.exists(data_path):
        print(f"❌ 文件不存在: {data_path}")
        print("   请先运行第二阶段生成 cleaned_weather_data.feather")
        return

    fe = FeatureEngineering(data_path)
    X, y = fe.run()

    print(f"\n📊 最终特征矩阵形状: {X.shape}")
    print(f"📊 目标变量形状: {y.shape}")
    print(f"\n特征矩阵预览:")
    print(X.head(10))


if __name__ == "__main__":
    main()