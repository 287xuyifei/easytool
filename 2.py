#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
青岛历史气温数据治理
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import jieba
import jieba.analyse
import plotly.express as px
import plotly.graph_objects as go

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

CN_STOPWORDS = set([
    '的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
    '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
    '自己', '这', '那', '但', '他', '她', '它', '我们', '你们', '他们', '可以',
    '天气', '气温', '温度', '最高', '最低', '平均', '历史', '青岛', '数据'
])


class WeatherDataGovernance:
    def __init__(self, data_path):
        self.data_path = data_path
        self.raw_data = None
        self.cleaned_data = None
        self.load_data()
        print("=" * 80)
        print("📊 青岛历史气温数据治理")
        print("=" * 80)

    def load_data(self):
        try:
            self.raw_data = pd.read_feather(self.data_path)
            print(f"✅ 成功加载数据: {self.data_path}")
            print(f"   数据形状: {self.raw_data.shape}")
            print(f"   列名: {list(self.raw_data.columns)}")
        except Exception as e:
            print(f"❌ 加载失败: {e}")
            raise

    def show_shape_comparison(self):
        raw_shape = self.raw_data.shape
        cleaned_shape = self.cleaned_data.shape if self.cleaned_data is not None else (0, 0)

        print("\n" + "=" * 80)
        print("📐 数据形状对比表")
        print("=" * 80)

        comparison = pd.DataFrame({
            '阶段': ['清洗前', '清洗后'],
            '行数': [raw_shape[0], cleaned_shape[0]],
            '列数': [raw_shape[1], cleaned_shape[1]],
            '变化行数': [0, cleaned_shape[0] - raw_shape[0]],
            '变化百分比': ['0%', f'{(cleaned_shape[0] - raw_shape[0]) / raw_shape[0] * 100:.1f}%' if raw_shape[
                                                                                                         0] > 0 else '0%']
        })
        print(comparison.to_string(index=False))
        return comparison

    def handle_missing_values(self, df):
        print("\n" + "=" * 80)
        print("🔧 缺失值处理")
        print("=" * 80)

        missing_before = df.isnull().sum()
        missing_cols = missing_before[missing_before > 0]
        if len(missing_cols) > 0:
            print(f"处理前缺失值: {missing_cols.to_dict()}")
        else:
            print("处理前缺失值: 无")

        df_processed = df.copy()

        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_processed[col].isnull().sum() > 0:
                median_val = df_processed[col].median()
                df_processed[col].fillna(median_val, inplace=True)
                print(f"  ✅ {col}: 中位数 {median_val:.1f} 填充")

        if 'date' in df_processed.columns:
            df_processed['date'] = df_processed['date'].ffill()
            print(f"  ✅ date: 前向填充")

        text_cols = df_processed.select_dtypes(include=['object']).columns
        for col in text_cols:
            if df_processed[col].isnull().sum() > 0:
                mode_val = df_processed[col].mode()[0] if len(df_processed[col].mode()) > 0 else 'unknown'
                df_processed[col].fillna(mode_val, inplace=True)
                print(f"  ✅ {col}: 众数 '{mode_val}' 填充")

        print(f"\n处理后缺失值总数: {df_processed.isnull().sum().sum()}")
        return df_processed

    def detect_outliers_iqr(self, df, columns=None):
        print("\n" + "=" * 80)
        print("🔍 异常值识别（IQR法）")
        print("=" * 80)

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns

        for col in columns:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                if len(outliers) > 0:
                    print(f"  📊 {col}: {len(outliers)} 个异常值 ({len(outliers) / len(df) * 100:.2f}%)")
                    print(f"     正常范围: [{lower_bound:.2f}, {upper_bound:.2f}]")
                else:
                    print(f"  ✅ {col}: 无异常值")

    def handle_outliers(self, df, method='clip'):
        print("\n" + "=" * 80)
        print(f"🛠️ 异常值处理 (方法: {method})")
        print("=" * 80)

        df_processed = df.copy()
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            Q1 = df_processed[col].quantile(0.25)
            Q3 = df_processed[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            outliers_count = len(df_processed[(df_processed[col] < lower) | (df_processed[col] > upper)])

            if outliers_count > 0:
                if method == 'clip':
                    df_processed[col] = df_processed[col].clip(lower, upper)
                    print(f"  ✅ {col}: 裁剪了 {outliers_count} 个异常值")

        return df_processed

    def clean_text(self, df):
        print("\n" + "=" * 80)
        print("📝 文本清洗与分词")
        print("=" * 80)

        ad_words = ['广告', '推荐', '点击', '下载', '扫码', '关注', '点赞', '转发']

        df_processed = df.copy()

        # 只处理weather列
        if 'weather' in df_processed.columns:
            col = 'weather'
            print(f"\n  📖 处理列: {col}")

            df_processed[col] = df_processed[col].astype(str)

            for word in ad_words:
                df_processed[col] = df_processed[col].str.replace(word, '', regex=False)

            df_processed[col] = df_processed[col].str.strip()
            df_processed[col] = df_processed[col].str.replace(r'\s+', ' ', regex=True)

            def tokenize_and_filter(text):
                if not text or len(text.strip()) == 0:
                    return ''
                words = jieba.lcut(text)
                filtered = [w for w in words if w not in CN_STOPWORDS and len(w.strip()) > 0]
                return ' '.join(filtered) if filtered else text

            df_processed[f'{col}_seg'] = df_processed[col].apply(tokenize_and_filter)

            non_empty = df_processed[df_processed[col] != '']
            if len(non_empty) > 0:
                sample_idx = non_empty.index[0]
                original = df_processed.loc[sample_idx, col][:50]
                segmented = df_processed.loc[sample_idx, f'{col}_seg'][:50]
                print(f"     分词示例: '{original}' → '{segmented}'")

            print(f"     ✅ 清洗完成")

        return df_processed

    def standardize_time(self, df):
        print("\n" + "=" * 80)
        print("⏰ 时间字段标准化")
        print("=" * 80)

        df_processed = df.copy()

        if 'date' in df_processed.columns:
            df_processed['date'] = pd.to_datetime(df_processed['date'], errors='coerce')

            invalid_dates = df_processed['date'].isna().sum()
            if invalid_dates > 0:
                print(f"  ⚠️ 发现 {invalid_dates} 条无效日期，尝试修复...")
                df_processed = df_processed.dropna(subset=['date'])
                print(f"  ✅ 删除无效日期后剩余 {len(df_processed)} 条")

            if len(df_processed) > 0:
                df_processed['year'] = df_processed['date'].dt.year
                df_processed['month'] = df_processed['date'].dt.month
                df_processed['day'] = df_processed['date'].dt.day
                df_processed['weekday'] = df_processed['date'].dt.dayofweek
                df_processed['quarter'] = df_processed['date'].dt.quarter
                df_processed['is_weekend'] = (df_processed['weekday'] >= 5).astype(int)

                def get_season(month):
                    if month in [3, 4, 5]:
                        return 0
                    elif month in [6, 7, 8]:
                        return 1
                    elif month in [9, 10, 11]:
                        return 2
                    else:
                        return 3

                df_processed['season'] = df_processed['month'].apply(get_season)

                print(f"  ✅ 时间范围: {df_processed['date'].min()} ~ {df_processed['date'].max()}")
                print(f"  ✅ 提取特征: year, month, day, weekday, quarter, is_weekend, season")

        return df_processed

    def encode_categories(self, df):
        print("\n" + "=" * 80)
        print("🏷️ 类别变量编码")
        print("=" * 80)

        df_processed = df.copy()

        if 'weather' in df_processed.columns:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            df_processed['weather_code'] = le.fit_transform(df_processed['weather'].astype(str))
            print(f"  ✅ weather: Label编码 → {df_processed['weather_code'].nunique()} 个类别")

        if 'city' in df_processed.columns:
            le = LabelEncoder()
            df_processed['city_code'] = le.fit_transform(df_processed['city'].astype(str))
            print(f"  ✅ city: Label编码 → {df_processed['city_code'].nunique()} 个类别")

        return df_processed

    def generate_statistics(self, df):
        print("\n" + "=" * 80)
        print("📈 统计摘要")
        print("=" * 80)

        numeric_cols = ['high_temp', 'low_temp', 'avg_temp', 'month', 'season']

        existing_cols = [col for col in numeric_cols if col in df.columns]

        if len(existing_cols) > 0:
            stats = df[existing_cols].describe().round(2)
            print("\n描述性统计:")
            print(stats)
            return stats

        return None

    def plot_distributions(self, df, save_path='output/distributions.png'):
        print("\n" + "=" * 80)
        print("📊 绘制分布直方图")
        print("=" * 80)

        os.makedirs('output', exist_ok=True)

        numeric_cols = ['high_temp', 'low_temp', 'avg_temp']

        existing_cols = [col for col in numeric_cols if col in df.columns]

        if len(existing_cols) == 0:
            print("⚠️ 无数值列，跳过绘图")
            return

        n_cols = len(existing_cols)
        fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))

        if n_cols == 1:
            axes = [axes]

        for i, col in enumerate(existing_cols):
            axes[i].hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7, color='steelblue')
            axes[i].set_title(f'{col} 分布', fontsize=12)
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('频次')
            axes[i].axvline(df[col].mean(), color='red', linestyle='--', label=f'均值: {df[col].mean():.1f}')
            axes[i].legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✅ 分布图已保存: {save_path}")

    def plot_correlation_heatmap(self, df, save_path='output/correlation.png'):
        print("\n" + "=" * 80)
        print("🔥 绘制相关系数热力图")
        print("=" * 80)

        numeric_cols = ['high_temp', 'low_temp', 'avg_temp', 'month', 'season']

        existing_cols = [col for col in numeric_cols if col in df.columns]

        if len(existing_cols) < 2:
            print("⚠️ 数值列不足2个，跳过热力图")
            return

        corr_matrix = df[existing_cols].corr()

        plt.figure(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', center=0)
        plt.title('特征相关系数热力图', fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✅ 热力图已保存: {save_path}")

    def plot_interactive_timeline(self, df, save_path='output/interactive_timeline.html'):
        print("\n" + "=" * 80)
        print("📈 绘制交互式时间趋势图")
        print("=" * 80)

        os.makedirs('output', exist_ok=True)

        if len(df) == 0:
            print("⚠️ 无数据，跳过交互式图表")
            return

        plot_df = df.copy()
        plot_df = plot_df.sort_values('date')

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=plot_df['date'],
            y=plot_df['high_temp'],
            mode='lines',
            name='最高气温',
            line=dict(color='red', width=2)
        ))

        fig.add_trace(go.Scatter(
            x=plot_df['date'],
            y=plot_df['low_temp'],
            mode='lines',
            name='最低气温',
            line=dict(color='blue', width=2)
        ))

        if 'avg_temp' in plot_df.columns:
            fig.add_trace(go.Scatter(
                x=plot_df['date'],
                y=plot_df['avg_temp'],
                mode='lines',
                name='平均气温',
                line=dict(color='green', width=2, dash='dash')
            ))

        fig.update_layout(
            title={'text': '青岛历史气温趋势图（交互式）', 'x': 0.5},
            xaxis_title='日期',
            yaxis_title='气温 (°C)',
            hovermode='x unified',
            template='plotly_white',
            width=1000,
            height=500
        )

        fig.update_xaxes(rangeslider_visible=True)

        fig.write_html(save_path)
        print(f"  ✅ 交互式时间趋势图已保存: {save_path}")

    def run_full_pipeline(self):
        print("\n原始数据信息:")
        print(f"  形状: {self.raw_data.shape}")
        print(f"  列名: {list(self.raw_data.columns)}")

        df = self.handle_missing_values(self.raw_data)
        self.detect_outliers_iqr(df)
        df = self.handle_outliers(df, method='clip')
        df = self.clean_text(df)
        df = self.standardize_time(df)

        if len(df) == 0:
            print("\n❌ 清洗后无数据，请检查原始数据格式")
            return df

        df = self.encode_categories(df)

        self.cleaned_data = df
        self.show_shape_comparison()
        self.generate_statistics(df)
        self.plot_distributions(df)
        self.plot_correlation_heatmap(df)
        self.plot_interactive_timeline(df)

        os.makedirs('output', exist_ok=True)
        df.to_csv('output/cleaned_weather_data.csv', index=False, encoding='utf-8-sig')
        df.to_feather('output/cleaned_weather_data.feather')

        print("\n✅ 清洗后数据已保存: output/cleaned_weather_data.csv")
        print("✅ Feather格式已保存: output/cleaned_weather_data.feather")

        return df


def main():
    data_path = r"D:\1\output\qingdao_phase1_2023_2026.feather"

    if not os.path.exists(data_path):
        print(f"❌ 文件不存在: {data_path}")
        return

    governor = WeatherDataGovernance(data_path)
    cleaned_df = governor.run_full_pipeline()

    if len(cleaned_df) > 0:
        print("\n" + "=" * 80)
        print("✅ 数据治理完成！")
        print("=" * 80)
        print("\n输出文件:")
        print("  - output/cleaned_weather_data.csv")
        print("  - output/cleaned_weather_data.feather")
        print("  - output/distributions.png")
        print("  - output/correlation.png")
        print("  - output/interactive_timeline.html")
        print("=" * 80)


if __name__ == "__main__":
    main()