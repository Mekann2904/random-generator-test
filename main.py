import numpy as np
import time
import threading
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

def verify_numpy_claims():
    print("=== NumPy Random 検証開始 ===")
    
    # ---------------------------------------------------------
    # 準備: MNIST相当のダミーデータ (60000サンプル, 784特徴量)
    # ---------------------------------------------------------
    data_size = 60000
    feature_size = 784
    batch_size = 128
    dummy_x = np.zeros((data_size, feature_size)) # メモリ確保のみ
    
    # 新しいGeneratorの準備
    rng = np.random.default_rng(42)

    results = {}

    # ---------------------------------------------------------
    # 検証 A: アルゴリズムの単純な処理速度 (MT19937 vs PCG64)
    # ---------------------------------------------------------
    print("\n[検証 A] 単純な処理速度比較 (100万回のサンプリング)...")
    
    # 旧方式
    start = time.time()
    for _ in range(1000):
        _ = np.random.choice(data_size, batch_size)
    old_duration = time.time() - start
    
    # 新方式
    start = time.time()
    for _ in range(1000):
        _ = rng.choice(data_size, batch_size)
    new_duration = time.time() - start
    
    results['Single-Thread'] = (old_duration, new_duration)
    print(f"  旧 (np.random): {old_duration:.4f} sec")
    print(f"  新 (Generator): {new_duration:.4f} sec")
    if new_duration < old_duration:
        print("  -> 新方式の方が高速です。")

    # ---------------------------------------------------------
    # 検証 B: グローバル状態による並列処理への影響 (ロック競合)
    # ---------------------------------------------------------
    print("\n[検証 B] マルチスレッド時のロック競合テスト...")
    # 4つのスレッドで同時に乱数を生成させてみる
    
    def task_old():
        # グローバルな状態を共有するため、裏でロックがかかる
        for _ in range(5000):
            np.random.random()

    def task_new():
        # スレッドごとに独自のGeneratorを持つ（ロック不要）
        local_rng = np.random.default_rng()
        for _ in range(5000):
            local_rng.random()

    # 旧方式の並列実行
    start = time.time()
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: task_old(), range(4)))
    old_thread_time = time.time() - start

    # 新方式の並列実行
    start = time.time()
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: task_new(), range(4)))
    new_thread_time = time.time() - start

    results['Multi-Thread'] = (old_thread_time, new_thread_time)
    print(f"  旧 (Shared State): {old_thread_time:.4f} sec")
    print(f"  新 (Independent):  {new_thread_time:.4f} sec")
    print("  -> 旧方式はグローバルロックの影響で並列化の効率が落ちやすい傾向にあります。")

    # ---------------------------------------------------------
    # 検証 C: axis引数の機能テスト (多次元配列の直接サンプリング)
    # ---------------------------------------------------------
    print("\n[検証 C] axis引数の有無 (2次元配列からの行サンプリング)...")
    
    # 小さなダミーデータ (5行3列)
    mini_data = np.arange(15).reshape(5, 3)
    
    # 旧方式: 失敗するはず
    try:
        np.random.choice(mini_data, 2, axis=0)
        print("  旧 (np.random): 成功 (想定外)")
    except TypeError as e:
        print(f"  旧 (np.random): エラー発生 (想定通り) -> {e}")
    except ValueError as e:
        print(f"  旧 (np.random): エラー発生 (想定通り) -> {e}")

    # 新方式: 成功するはず
    try:
        sample = rng.choice(mini_data, 2, axis=0)
        print(f"  新 (Generator): 成功 -> shape: {sample.shape}")
    except Exception as e:
        print(f"  新 (Generator): エラー発生 -> {e}")

    # ---------------------------------------------------------
    # プロット作成
    # ---------------------------------------------------------
    labels = ['Single-Thread Speed\n(Lower is better)', 'Multi-Thread Speed\n(Lower is better)']
    old_times = [results['Single-Thread'][0], results['Multi-Thread'][0]]
    new_times = [results['Single-Thread'][1], results['Multi-Thread'][1]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, old_times, width, label='Old (np.random)', color='#ff9999')
    rects2 = ax.bar(x + width/2, new_times, width, label='New (Generator)', color='#66b3ff')

    ax.set_ylabel('Execution Time (seconds)')
    ax.set_title('NumPy Random: Legacy vs New Generator Performance')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    # 値のラベル付け
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}s',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    verify_numpy_claims()
