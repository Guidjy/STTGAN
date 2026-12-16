import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from boruta import BorutaPy
import warnings
warnings.filterwarnings('ignore')


def load_ambiental_data(filepath='data/ambiental/ambiental_train_100.csv'):
    print("=" * 70)
    print("CARREGAMENTO DE DADOS")
    print("=" * 70)

    df = pd.read_csv(filepath)
    print(f"✓ Dataset carregado: {df.shape[0]} linhas × {df.shape[1]} colunas")
    print(f"✓ Colunas: {list(df.columns)}\n")

    return df


def prepare_data(df):
    print("=" * 70)
    print("PREPARAÇÃO DE DADOS")
    print("=" * 70)

    y = df['Risk_Level'].values
    X = df.drop(columns=['Risk_Level']).values
    feature_names = df.drop(columns=['Risk_Level']).columns.tolist()

    print(f"✓ Features: {len(feature_names)}")
    print(f"✓ Target: Risk_Level (0: Baixo Risco, 1: Alto Risco)")
    print(f"✓ Distribuição target: {np.bincount(y.astype(int))}")
    print(f"✓ X shape: {X.shape}")
    print(f"✓ y shape: {y.shape}\n")

    return X, y, feature_names


def run_boruta(X, y, feature_names, n_estimators=100, random_state=42, max_iter=100):
    print("=" * 70)
    print("EXECUÇÃO DO ALGORITMO BORUTA")
    print("=" * 70)

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        max_depth=None,
        verbose=0
    )

    boruta = BorutaPy(
        estimator=rf,
        n_estimators=n_estimators,
        random_state=random_state,
        verbose=1,
        max_iter=max_iter
    )

    print(f"Executando Boruta com {n_estimators} árvores...\n")
    boruta.fit(X, y)
    print()

    return boruta, rf


def analyze_results(boruta, feature_names):
    print("=" * 70)
    print("ANÁLISE DE RESULTADOS")
    print("=" * 70)

    results = pd.DataFrame({
        'Feature': feature_names,
        'Ranking': boruta.ranking_,
        'Support': boruta.support_,
        'Support_Weak': boruta.support_weak_
    }).sort_values('Ranking')

    confirmed = results[results['Support'] == True]
    tentative = results[results['Support_Weak'] == True]
    rejected = results[(results['Support'] == False) & (results['Support_Weak'] == False)]

    print(f"\n📊 FEATURES CONFIRMADAS (Importantes): {len(confirmed)}")
    for idx, row in confirmed.iterrows():
        print(f"   • {row['Feature']:30s} (Rank: {row['Ranking']})")

    print(f"\n🤔 FEATURES TENTATIVAS (Indecisas): {len(tentative)}")
    for idx, row in tentative.iterrows():
        print(f"   • {row['Feature']:30s} (Rank: {row['Ranking']})")

    print(f"\n❌ FEATURES REJEITADAS (Não importantes): {len(rejected)}")
    for idx, row in rejected.iterrows():
        print(f"   • {row['Feature']:30s} (Rank: {row['Ranking']})")

    print()

    return results, confirmed, tentative, rejected


def plot_boruta_results(results, confirmed, tentative, rejected, output_dir='output'):
    print("=" * 70)
    print("GERANDO VISUALIZAÇÕES")
    print("=" * 70)

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Análise Boruta - Importância de Features para Prever Risk_Level',
                 fontsize=16, fontweight='bold')

    ax1 = axes[0, 0]
    colors = ['#2ecc71' if x else '#e74c3c' if y else '#f39c12'
              for x, y in zip(results['Support'], results['Support_Weak'])]
    ax1.barh(results['Feature'], results['Ranking'], color=colors)
    ax1.set_xlabel('Ranking (menor = melhor)', fontweight='bold')
    ax1.set_title('Ranking de Todas as Features')
    ax1.invert_yaxis()

    ax2 = axes[0, 1]
    categories = ['Confirmadas', 'Tentativas', 'Rejeitadas']
    counts = [len(confirmed), len(tentative), len(rejected)]
    colors_cat = ['#2ecc71', '#f39c12', '#e74c3c']
    ax2.pie(counts, labels=categories, autopct='%1.1f%%', colors=colors_cat, startangle=90)
    ax2.set_title(f'Distribuição de Features\n(Total: {len(results)})')

    ax3 = axes[1, 0]
    if len(confirmed) > 0:
        confirmed_sorted = confirmed.sort_values('Ranking')
        ax3.barh(confirmed_sorted['Feature'], confirmed_sorted['Ranking'], color='#2ecc71')
        ax3.set_xlabel('Ranking', fontweight='bold')
        ax3.set_title('Features Confirmadas (Top)')
        ax3.invert_yaxis()
    else:
        ax3.text(0.5, 0.5, 'Nenhuma feature confirmada', ha='center', va='center')
        ax3.set_title('Features Confirmadas')

    ax4 = axes[1, 1]
    if len(tentative) > 0:
        tentative_sorted = tentative.sort_values('Ranking')
        ax4.barh(tentative_sorted['Feature'], tentative_sorted['Ranking'], color='#f39c12')
        ax4.set_xlabel('Ranking', fontweight='bold')
        ax4.set_title('Features Tentativas (Indecisas)')
        ax4.invert_yaxis()
    else:
        ax4.text(0.5, 0.5, 'Nenhuma feature tentativa', ha='center', va='center')
        ax4.set_title('Features Tentativas')

    plt.tight_layout()
    output_path = f'{output_dir}/boruta_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Gráfico salvo: {output_path}")

    return fig


def save_report(results, confirmed, tentative, rejected, output_dir='output'):
    print("\n" + "=" * 70)
    print("SALVANDO RELATÓRIOS")
    print("=" * 70)

    results_path = f'{output_dir}/boruta_results.csv'
    results.to_csv(results_path, index=False)
    print(f"✓ Resultados completos: {results_path}")

    confirmed_path = f'{output_dir}/boruta_confirmed_features.csv'
    confirmed.to_csv(confirmed_path, index=False)
    print(f"✓ Features confirmadas: {confirmed_path}")

    report_path = f'{output_dir}/boruta_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("ANÁLISE BORUTA - IMPORTÂNCIA DE FEATURES\n")
        f.write("Dataset: Ambiental (Roadkill Fauna Analysis)\n")
        f.write("Target: Risk_Level\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"RESUMO EXECUTIVO\n")
        f.write("-" * 70 + "\n")
        f.write(f"Total de features: {len(results)}\n")
        f.write(f"Features confirmadas (importantes): {len(confirmed)}\n")
        f.write(f"Features tentativas (indecisas): {len(tentative)}\n")
        f.write(f"Features rejeitadas (não importantes): {len(rejected)}\n\n")

        f.write(f"FEATURES CONFIRMADAS\n")
        f.write("-" * 70 + "\n")
        for idx, row in confirmed.iterrows():
            f.write(f"{row['Feature']:30s} | Ranking: {row['Ranking']}\n")
        f.write("\n")

        f.write(f"FEATURES TENTATIVAS\n")
        f.write("-" * 70 + "\n")
        if len(tentative) > 0:
            for idx, row in tentative.iterrows():
                f.write(f"{row['Feature']:30s} | Ranking: {row['Ranking']}\n")
        else:
            f.write("Nenhuma feature tentativa\n")
        f.write("\n")

        f.write(f"FEATURES REJEITADAS\n")
        f.write("-" * 70 + "\n")
        for idx, row in rejected.iterrows():
            f.write(f"{row['Feature']:30s} | Ranking: {row['Ranking']}\n")
        f.write("\n")

        f.write("-" * 70 + "\n")
        f.write("RECOMENDAÇÃO\n")
        f.write("-" * 70 + "\n")
        f.write(f"Use as {len(confirmed)} features confirmadas para treinar seu modelo.\n")
        if len(tentative) > 0:
            f.write(f"Considere {len(tentative)} features tentativas com cautela.\n")

    print(f"✓ Relatório detalhado: {report_path}")
    print()


def main():
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + "ANÁLISE BORUTA - SELEÇÃO DE FEATURES IMPORTANTES".center(68) + "║")
    print("║" + "Dataset: Ambiental (Roadkill Fauna Analysis)".center(68) + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "=" * 68 + "╝")
    print()

    df = load_ambiental_data()
    X, y, feature_names = prepare_data(df)
    boruta, rf = run_boruta(X, y, feature_names, n_estimators=100, max_iter=100)
    results, confirmed, tentative, rejected = analyze_results(boruta, feature_names)
    plot_boruta_results(results, confirmed, tentative, rejected)
    save_report(results, confirmed, tentative, rejected)

    print("=" * 70)
    print("✅ ANÁLISE CONCLUÍDA COM SUCESSO!")
    print("=" * 70)
    print(f"\nResumo:")
    print(f"  • {len(confirmed)} features confirmadas")
    print(f"  • {len(tentative)} features tentativas")
    print(f"  • {len(rejected)} features rejeitadas")
    print(f"\nArquivos gerados em 'output/':")
    print(f"  • boruta_results.csv")
    print(f"  • boruta_confirmed_features.csv")
    print(f"  • boruta_report.txt")
    print(f"  • boruta_analysis.png")
    print()


if __name__ == "__main__":
    main()
