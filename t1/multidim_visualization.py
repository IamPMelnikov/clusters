"""
Модуль для кластеризации и визуализации многомерных данных.
Адаптирован под пользовательские табличные датасеты (DataFrame).
"""

import warnings
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, MDS, TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

warnings.filterwarnings('ignore')

try:
  import umap

  HAS_UMAP = True
except ImportError:
  HAS_UMAP = False

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['figure.dpi'] = 100


class HighDimVisualizer:
  """
    Класс для кластеризации и визуализации многомерных данных.
    Принимает pandas.DataFrame, выполняет масштабирование, кластеризацию
    и строит набор 2D/3D и интерактивных графиков.
    """

  def __init__(self, random_state=42):
    self.random_state = random_state
    np.random.seed(random_state)
    self.df = None
    self.X = None
    self.y = None
    self.feature_names = None
    self.class_names = None
    self.cluster_model = None

  def load_df(
      self,
      df,
      class_column=None,
      class_names=None,
      scale=True,
      drop_columns=None,
  ):
    """
        Загрузка DataFrame в визуализатор.

        Parameters:
        -----------
        df : pd.DataFrame
            Исходный подготовленный датасет
        class_column : str or None
            Имя столбца с метками классов/кластеров (если уже есть).
            Если None — метки будут получены при вызове run_clustering().
        class_names : dict or None
            Словарь соответствия числовых меток и названий {0: 'Название', ...}
        scale : bool
            Применять ли StandardScaler к признакам
        drop_columns : list or None
            Дополнительные столбцы, которые нужно исключить из признаков
        """
    self.df = df.copy()
    cols_to_drop = []

    if drop_columns:
      cols_to_drop.extend([c for c in drop_columns if c in self.df.columns])

    if class_column and class_column in self.df.columns:
      self.y = self.df[class_column].values
      cols_to_drop.append(class_column)
    else:
      self.y = np.zeros(len(self.df), dtype=int)

    X_df = self.df.drop(columns=cols_to_drop)
    # Оставляем только числовые признаки
    X_df = X_df.select_dtypes(include=[np.number])

    self.feature_names = list(X_df.columns)
    X_raw = X_df.values

    if scale:
      scaler = StandardScaler()
      self.X = scaler.fit_transform(X_raw)
    else:
      self.X = X_raw

    self.class_names = class_names
    print(
        f'Данные загружены: {self.X.shape[0]} объектов,'
        f' {self.X.shape[1]} признаков.'
    )

  def _get_label_name(self, label_val):
    """Возвращает читаемое имя кластера/класса."""
    int_val = int(label_val)
    if int_val == -1:
      return 'Шум (-1)'
    if self.class_names and int_val in self.class_names:
      return f'{self.class_names[int_val]} ({int_val})'
    return f'Кластер {int_val}'

  def find_optimal_clusters(self, k_range=range(2, 9)):
    """
        Подбор оптимального числа кластеров для KMeans
        методом локтя (Inertia) и коэффициента силуэта (Silhouette Score).
        """
    print('\n--- Подбор оптимального числа кластеров (K-Means) ---')
    inertias = []
    silhouettes = []

    for k in k_range:
      km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
      labels = km.fit_predict(self.X)
      inertias.append(km.inertia_)
      silhouettes.append(silhouette_score(self.X, labels))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(list(k_range), inertias, 'bo-', linewidth=2)
    axes[0].set_title('Метод локтя (Inertia)')
    axes[0].set_xlabel('Количество кластеров (k)')
    axes[0].set_ylabel('Inertia')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(list(k_range), silhouettes, 'go-', linewidth=2)
    axes[1].set_title('Коэффициент силуэта (Silhouette Score)')
    axes[1].set_xlabel('Количество кластеров (k)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    print(
        f'Рекомендуемое число кластеров по максимуму силуэта: k = {best_k}'
        f' (score = {max(silhouettes):.3f})'
    )
    return best_k

  def run_clustering(self, method='kmeans', n_clusters=3, eps=2.5, min_samples=10, cluster_names=None):
    """
        Выполнение кластеризации и сохранение меток в self.y.

        Parameters:
        -----------
        method : str
            'kmeans' или 'dbscan'
        n_clusters : int
            Число кластеров для KMeans
        eps : float
            Радиус окрестности для DBSCAN
        min_samples : int
            Минимальное число соседей для DBSCAN
        cluster_names : dict or None
            Словарь названий кластеров {0: 'Эконом', 1: 'Стандарт', ...}
        """
    print(f'\n--- Запуск кластеризации ({method.upper()}) ---')
    if method.lower() == 'kmeans':
      self.cluster_model = KMeans(
          n_clusters=n_clusters, random_state=self.random_state, n_init=10
      )
      self.y = self.cluster_model.fit_predict(self.X)
    elif method.lower() == 'dbscan':
      self.cluster_model = DBSCAN(eps=eps, min_samples=min_samples)
      self.y = self.cluster_model.fit_predict(self.X)
    else:
      raise ValueError("Поддерживаются только методы 'kmeans' и 'dbscan'")

    if cluster_names:
      self.class_names = cluster_names
    else:
      self.class_names = {
          int(c): f'Кластер {int(c)}' for c in np.unique(self.y) if c != -1
      }

    self.df['Cluster'] = self.y

    unique, counts = np.unique(self.y, return_counts=True)
    print('Распределение объектов по кластерам:')
    for u, c in zip(unique, counts):
      print(f'  {self._get_label_name(u)}: {c} объектов ({c/len(self.y):.1%})')

    if len(unique) > 1 and not (len(unique) == 1 and unique[0] == -1):
      score = silhouette_score(self.X, self.y)
      print(f'Silhouette Score: {score:.3f}')

    return self.y

  def plot_pairplot(self, selected_features=None, n_features=5):
    """
        Парные диаграммы рассеяния для выбранных признаков.
        """
    print('\n1. Парные диаграммы рассеяния (PairPlot)')

    if selected_features:
      cols = [f for f in selected_features if f in self.feature_names]
      indices = [self.feature_names.index(f) for f in cols]
    else:
      n_features = min(n_features, self.X.shape[1])
      indices = np.random.choice(self.X.shape[1], n_features, replace=False)

    df_plot = pd.DataFrame(
        self.X[:, indices], columns=[self.feature_names[i] for i in indices]
    )
    df_plot['Cluster'] = [self._get_label_name(val) for val in self.y]

    g = sns.pairplot(
        df_plot,
        hue='Cluster',
        palette='viridis',
        diag_kind='kde',
        plot_kws={'alpha': 0.6, 's': 25},
    )
    g.fig.suptitle(
        f'Pairplot по {len(indices)} ключевым признакам', y=1.02
    )
    plt.show()

  def plot_correlation_heatmap(self):
    """
        Тепловая карта корреляций между признаками.
        """
    print('\n2. Тепловая карта корреляций')

    df_corr = pd.DataFrame(self.X, columns=self.feature_names)
    corr_matrix = df_corr.corr()

    plt.figure(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)

    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap=cmap,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8},
        annot=True,
        fmt='.2f',
        annot_kws={'size': 7},
    )
    plt.title('Матрица корреляций признаков', fontsize=16)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

  def plot_pca_2d_3d(self):
    """
        Визуализация PCA в 2D и 3D.
        """
    print('\n3. Визуализация PCA (2D и 3D)')

    pca = PCA(n_components=3, random_state=self.random_state)
    X_pca = pca.fit_transform(self.X)

    explained_variance = pca.explained_variance_ratio_
    print(f'Объясненная дисперсия (PC1-PC3): {explained_variance}')
    print(f'Суммарная объясненная дисперсия: {sum(explained_variance):.3f}')

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    unique_labels = np.unique(self.y)
    cmap = plt.cm.get_cmap('viridis', len(unique_labels))

    for idx, label in enumerate(unique_labels):
      mask = self.y == label
      axes[0].scatter(
          X_pca[mask, 0],
          X_pca[mask, 1],
          color=cmap(idx),
          label=self._get_label_name(label),
          alpha=0.7,
          edgecolors='k',
          linewidth=0.4,
          s=35,
      )

    axes[0].set_xlabel(f'PC1 ({explained_variance[0]:.2%})')
    axes[0].set_ylabel(f'PC2 ({explained_variance[1]:.2%})')
    axes[0].set_title('PCA 2D проекция кластеров')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(title='Сегменты')

    ax3d = axes[1]
    ax3d.remove()
    ax3d = fig.add_subplot(122, projection='3d')

    for idx, label in enumerate(unique_labels):
      mask = self.y == label
      ax3d.scatter3D(
          X_pca[mask, 0],
          X_pca[mask, 1],
          X_pca[mask, 2],
          color=cmap(idx),
          label=self._get_label_name(label),
          alpha=0.7,
          edgecolors='k',
          linewidth=0.4,
          s=30,
      )

    ax3d.set_xlabel(f'PC1 ({explained_variance[0]:.2%})')
    ax3d.set_ylabel(f'PC2 ({explained_variance[1]:.2%})')
    ax3d.set_zlabel(f'PC3 ({explained_variance[2]:.2%})')
    ax3d.set_title('PCA 3D проекция кластеров')

    plt.tight_layout()
    plt.show()

    self.plot_explained_variance()

  def plot_explained_variance(self):
    """
        График объясненной дисперсии PCA по всем компонентам.
        """
    pca_full = PCA().fit(self.X)
    explained_variance = pca_full.explained_variance_ratio_

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.bar(
        range(1, len(explained_variance) + 1), explained_variance, alpha=0.7
    )
    plt.xlabel('Номер главной компоненты')
    plt.ylabel('Доля объясненной дисперсии')
    plt.title('Объясненная дисперсия по компонентам')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    cumulative_variance = np.cumsum(explained_variance)
    plt.plot(
        range(1, len(cumulative_variance) + 1),
        cumulative_variance,
        'b-o',
        linewidth=2,
        markersize=5,
    )
    plt.axhline(
        y=0.95, color='r', linestyle='--', alpha=0.7, label='95% дисперсии'
    )
    plt.axhline(
        y=0.90, color='g', linestyle='--', alpha=0.7, label='90% дисперсии'
    )
    plt.xlabel('Количество компонент')
    plt.ylabel('Кумулятивная объясненная дисперсия')
    plt.title('Кумулятивная объясненная дисперсия')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.show()

  def plot_tsne_visualization(self):
    """
        Визуализация t-SNE проекции с разными значениями perplexity.
        """
    print('\n4. Визуализация t-SNE')

    if self.X.shape[1] > 50:
      pca = PCA(n_components=50, random_state=self.random_state)
      X_reduced = pca.fit_transform(self.X)
    else:
      X_reduced = self.X

    perplexities = [10, 30, 50]
    fig, axes = plt.subplots(1, len(perplexities), figsize=(18, 5))
    unique_labels = np.unique(self.y)
    cmap = plt.cm.get_cmap('tab10', len(unique_labels))

    for i, perplexity in enumerate(perplexities):
      tsne = TSNE(
          n_components=2,
          perplexity=perplexity,
          random_state=self.random_state,
          max_iter=1000,
      )
      X_tsne = tsne.fit_transform(X_reduced)

      for idx, label in enumerate(unique_labels):
        mask = self.y == label
        axes[i].scatter(
            X_tsne[mask, 0],
            X_tsne[mask, 1],
            color=cmap(idx),
            label=self._get_label_name(label),
            alpha=0.7,
            s=25,
            edgecolors='k',
            linewidth=0.3,
        )

      axes[i].set_title(f't-SNE (perplexity={perplexity})')
      axes[i].set_xlabel('t-SNE 1')
      axes[i].set_ylabel('t-SNE 2')
      axes[i].grid(True, alpha=0.3)
      if i == 0:
        axes[i].legend(title='Сегменты', fontsize=8)

    plt.tight_layout()
    plt.show()

  def plot_umap_visualization(self):
    """
        Визуализация UMAP проекции.
        """
    print('\n5. Визуализация UMAP')
    if not HAS_UMAP:
      print('UMAP не установлен. Установите: pip install umap-learn')
      return

    n_neighbors_list = [5, 15, 50]
    min_dists = [0.1, 0.5, 0.99]

    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    axes = axes.flatten()
    unique_labels = np.unique(self.y)
    cmap = plt.cm.get_cmap('Spectral', len(unique_labels))

    plot_idx = 0
    for n_neighbors in n_neighbors_list:
      for min_dist in min_dists:
        umap_model = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=self.random_state,
        )
        X_umap = umap_model.fit_transform(self.X)

        for idx, label in enumerate(unique_labels):
          mask = self.y == label
          axes[plot_idx].scatter(
              X_umap[mask, 0],
              X_umap[mask, 1],
              color=cmap(idx),
              label=self._get_label_name(label),
              alpha=0.7,
              s=20,
              edgecolors='k',
              linewidth=0.2,
          )

        axes[plot_idx].set_title(
            f'UMAP (neighbors={n_neighbors}, min_dist={min_dist})'
        )
        axes[plot_idx].set_xlabel('UMAP 1')
        axes[plot_idx].set_ylabel('UMAP 2')
        axes[plot_idx].grid(True, alpha=0.3)
        plot_idx += 1

    plt.tight_layout()
    plt.show()

  def plot_parallel_coordinates(self, selected_features=None, n_features=10):
    """
        Параллельные координаты.
        """
    print('\n6. Параллельные координаты')

    if selected_features:
      cols = [f for f in selected_features if f in self.feature_names]
      indices = [self.feature_names.index(f) for f in cols]
    else:
      n_features = min(n_features, self.X.shape[1])
      indices = np.random.choice(self.X.shape[1], n_features, replace=False)

    df_sub = pd.DataFrame(
        self.X[:, indices], columns=[self.feature_names[i] for i in indices]
    )

    scaler = MinMaxScaler()
    df_scaled = pd.DataFrame(
        scaler.fit_transform(df_sub), columns=df_sub.columns
    )
    df_scaled['Cluster'] = self.y

    plt.figure(figsize=(14, 7))

    n_samples_plot = min(250, len(df_scaled))
    sample_indices = np.random.choice(
        len(df_scaled), n_samples_plot, replace=False
    )
    df_plot = df_scaled.iloc[sample_indices]

    unique_classes = np.unique(self.y)
    colors_plt = cm.tab10(np.linspace(0, 1, len(unique_classes)))

    for i, class_val in enumerate(unique_classes):
      class_data = df_plot[df_plot['Cluster'] == class_val].iloc[:, :-1]
      for j in range(len(class_data)):
        plt.plot(
            range(len(indices)),
            class_data.iloc[j],
            color=colors_plt[i],
            alpha=0.25,
            linewidth=0.6,
        )

    plt.xticks(
        range(len(indices)),
        [self.feature_names[i] for i in indices],
        rotation=45,
        ha='right',
    )
    plt.xlabel('Признаки')
    plt.ylabel('Нормализованное значение [0..1]')
    plt.title('Параллельные координаты по кластерам')
    plt.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D(
            [0],
            [0],
            color=colors_plt[i],
            lw=2,
            label=self._get_label_name(class_val),
        )
        for i, class_val in enumerate(unique_classes)
    ]
    plt.legend(handles=legend_elements, title='Сегменты')

    plt.tight_layout()
    plt.show()

  def plot_radar_chart(self, selected_features=None, n_features=6):
    """
        Радар-чарты для центроидов кластеров (профили сегментов).
        """
    print('\n7. Радар-чарты центроидов по кластерам')

    if selected_features:
      cols = [f for f in selected_features if f in self.feature_names]
      indices = [self.feature_names.index(f) for f in cols]
    else:
      n_features = min(n_features, self.X.shape[1])
      indices = np.random.choice(self.X.shape[1], n_features, replace=False)

    selected_names = [self.feature_names[i] for i in indices]
    num_vars = len(indices)

    # Нормализуем выбранные признаки в [0, 1] для наглядности лепестков
    scaler = MinMaxScaler()
    X_norm = scaler.fit_transform(self.X[:, indices])

    unique_classes = np.unique(self.y)
    fig, axes = plt.subplots(
        1,
        len(unique_classes),
        figsize=(6 * len(unique_classes), 6),
        subplot_kw=dict(projection='polar'),
    )

    if len(unique_classes) == 1:
      axes = [axes]

    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    for idx, class_val in enumerate(unique_classes):
      class_data = X_norm[self.y == class_val]
      values = class_data.mean(axis=0).tolist()
      values += values[:1]

      axes[idx].plot(angles, values, 'o-', linewidth=2)
      axes[idx].fill(angles, values, alpha=0.25)
      axes[idx].set_xticks(angles[:-1])
      axes[idx].set_xticklabels(selected_names, fontsize=9)
      axes[idx].set_ylim(0, 1)
      axes[idx].set_title(self._get_label_name(class_val), size=13, y=1.1)
      axes[idx].grid(True)

    plt.suptitle(
        'Радар-чарты профилей кластеров (нормализованные средние)', fontsize=15
    )
    plt.tight_layout()
    plt.show()

  def plot_interactive_3d(self, filename='interactive_3d_clusters.html'):
    """
        Интерактивная 3D визуализация с использованием Plotly.
        """
    print('\n8. Интерактивная 3D визуализация')

    pca = PCA(n_components=3, random_state=self.random_state)
    X_pca = pca.fit_transform(self.X)
    explained_variance = pca.explained_variance_ratio_

    hover_texts = [
        f'{self._get_label_name(label)}<br>Объект №{i}'
        for i, label in enumerate(self.y)
    ]

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=X_pca[:, 0],
                y=X_pca[:, 1],
                z=X_pca[:, 2],
                mode='markers',
                marker=dict(
                    size=5,
                    color=self.y,
                    colorscale='Viridis',
                    opacity=0.85,
                    showscale=True,
                ),
                text=hover_texts,
                hoverinfo='text',
            )
        ]
    )

    fig.update_layout(
        title=(
            '3D PCA проекция кластеров<br>Объясненная дисперсия:'
            f' {sum(explained_variance):.2%}'
        ),
        scene=dict(
            xaxis_title=f'PC1 ({explained_variance[0]:.2%})',
            yaxis_title=f'PC2 ({explained_variance[1]:.2%})',
            zaxis_title=f'PC3 ({explained_variance[2]:.2%})',
        ),
        width=950,
        height=750,
    )

    fig.write_html(filename)
    print(f'  Интерактивный 3D-график сохранен в файл: {filename}')
    fig.show()

  def compare_dim_reduction_methods(self):
    """
        Сравнение различных методов уменьшения размерности.
        """
    print('\n9. Сравнение методов уменьшения размерности')

    methods = [
        ('PCA', PCA(n_components=2, random_state=self.random_state)),
        (
            't-SNE',
            TSNE(
                n_components=2,
                random_state=self.random_state,
                perplexity=30,
                max_iter=1000,
            ),
        ),
        ('MDS', MDS(n_components=2, random_state=self.random_state)),
        ('Isomap', Isomap(n_components=2, n_neighbors=10)),
    ]

    if HAS_UMAP:
      methods.append(
          ('UMAP', umap.UMAP(n_components=2, random_state=self.random_state))
      )

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()
    unique_labels = np.unique(self.y)
    cmap = plt.cm.get_cmap('tab10', len(unique_labels))

    for idx, (name, model) in enumerate(methods):
      if idx >= len(axes):
        break
      print(f'  Применяем {name}...')
      try:
        X_emb = model.fit_transform(self.X)
        for l_idx, label in enumerate(unique_labels):
          mask = self.y == label
          axes[idx].scatter(
              X_emb[mask, 0],
              X_emb[mask, 1],
              color=cmap(l_idx),
              label=self._get_label_name(label),
              alpha=0.7,
              s=25,
              edgecolors='k',
              linewidth=0.3,
          )
        axes[idx].set_title(name)
        axes[idx].set_xlabel('Component 1')
        axes[idx].set_ylabel('Component 2')
        axes[idx].grid(True, alpha=0.3)
        if idx == 0:
          axes[idx].legend(fontsize=8)
      except Exception as e:
        axes[idx].text(
            0.5,
            0.5,
            f'Error:\n{str(e)}',
            ha='center',
            va='center',
            transform=axes[idx].transAxes,
        )
        axes[idx].set_title(f'{name} (failed)')

    for idx in range(len(methods), len(axes)):
      fig.delaxes(axes[idx])

    plt.suptitle('Сравнение методов уменьшения размерности', fontsize=16)
    plt.tight_layout()
    plt.show()

  def get_cluster_summary(self, key_features=None):
    """
        Вывод таблицы средних значений признаков по каждому кластеру
        для интерпретации результатов.
        """
    print('\n--- Сводная таблица средних значений по кластерам ---')
    summary_df = self.df.copy()
    summary_df['Segment'] = [self._get_label_name(val) for val in self.y]
    cols = key_features if key_features else self.feature_names[:10]
    cols = [c for c in cols if c in summary_df.columns]
    return summary_df.groupby('Segment')[cols].mean().round(2)

  def run_full_visualization(self, key_features=None):
    """
        Запуск полного конвейера визуализации кластеров.
        """
    print('=' * 60)
    print('ПОЛНАЯ ВИЗУАЛИЗАЦИЯ КЛАСТЕРИЗАЦИИ ДАННЫХ')
    print('=' * 60)

    self.plot_pairplot(selected_features=key_features, n_features=5)
    self.plot_correlation_heatmap()
    self.plot_pca_2d_3d()
    self.plot_tsne_visualization()
    self.plot_parallel_coordinates(
        selected_features=key_features, n_features=8
    )
    self.plot_radar_chart(selected_features=key_features, n_features=6)
    self.compare_dim_reduction_methods()
    self.plot_umap_visualization()
    self.plot_interactive_3d()

    print('\n' + '=' * 60)
    print('ВИЗУАЛИЗАЦИЯ ЗАВЕРШЕНА')
    print('=' * 60)
