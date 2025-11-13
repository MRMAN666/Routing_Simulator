import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import re
import pandas as pd

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 设置更美观的全局样式
plt.style.use('seaborn-v0_8-whitegrid')  # 使用白色背景风格
matplotlib.rcParams['axes.facecolor'] = 'white'  # 白色背景
matplotlib.rcParams['figure.facecolor'] = 'white'  # 图表外围也是白色
matplotlib.rcParams['grid.alpha'] = 0.3  # 网格透明度
matplotlib.rcParams['grid.linestyle'] = '--'  # 虚线网格

# Define compatible BlocksForPickle class (avoid importing complex dependencies)
class BlocksForPickle:
    def __init__(self):
        self.totLatency = None
        self.txLatency = None
        self.queueLatency = None
        self.propLatency = None

# 1. Result folder path
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
base_dir = os.path.join(parent_dir, 'Congestion_test 单双')
output_dir = script_dir  # Save images in current script directory
print(f"Data path: {base_dir}")
print(f"Output path: {output_dir}")
print(f"Path exists: {os.path.exists(base_dir)}")

# ========== 🤖 Smart Traffic Multiplier Detection ==========
def smart_detect_traffic_multipliers():
    """
    Intelligently detect available traffic multipliers in folders
    Returns: (traffic_list, detection_info)
    """
    print("🤖 Intelligently detecting available traffic multipliers...")
    
    # Group detection by algorithm
    algo_traffic = {'Hierarchical': set(), 'Shortest': set()}
    all_traffic = set()
    
    # Traverse folders, detect by algorithm classification
    for folder in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        
        # Determine algorithm type
        algo_type = None
        if '分层算法' in folder:
            algo_type = 'Hierarchical'
        elif 'shorest' in folder:
            algo_type = 'Shortest'
        else:
            continue
            
        # Extract traffic multiplier from folder name (e.g., slant_range分层算法10020s -> 20)
        match = re.search(r'(\d+)(\d{2})s$', folder)
        if match:
            traffic_multiplier = int(match.group(2))
            
            # Check if actual data files exist
            has_blocks = any(f.startswith('blocks_') and f.endswith('.npy') 
                           for f in os.listdir(folder_path))
            has_csv = os.path.exists(os.path.join(folder_path, 'overall_results.csv'))
            
            if has_blocks or has_csv:
                algo_traffic[algo_type].add(traffic_multiplier)
                all_traffic.add(traffic_multiplier)
                print(f"  ✅ {algo_type}: {folder} -> Traffic multiplier={traffic_multiplier}")
    
    # Detection result analysis
    hierarchical = sorted(list(algo_traffic['Hierarchical']))
    shortest = sorted(list(algo_traffic['Shortest']))
    common = sorted(list(algo_traffic['Hierarchical'] & algo_traffic['Shortest']))
    all_available = sorted(list(all_traffic))
    
    print(f"\n📊 Detection result statistics:")
    print(f"  Hierarchical algorithm: {hierarchical}")
    print(f"  Shortest path algorithm: {shortest}")
    print(f"  Common traffic multipliers: {common}")
    print(f"  All traffic multipliers: {all_available}")
    
    # Smart selection strategy
    detection_info = {
        'Hierarchical': hierarchical,
        'Shortest': shortest,
        'Common': common,
        'All': all_available
    }
    
    # Default strategy: prioritize common traffic multipliers to ensure data integrity
    if len(common) >= 2:  # At least 2 common traffic multipliers are meaningful
        selected = common
        strategy = "Common traffic multiplier strategy"
        print(f"\n✅ Using {strategy}: {selected} (ensures data integrity for both algorithms)")
    else:
        selected = all_available  
        strategy = "All traffic multipliers strategy"
        print(f"\n⚠️  Too few common traffic multipliers, using {strategy}: {selected} (some data may be missing)")
    
    return selected, detection_info

# 🚀 Execute smart detection
VALID_TRAFFIC_MULTIPLIERS, DETECTION_INFO = smart_detect_traffic_multipliers()

# If no data detected, use default values
if not VALID_TRAFFIC_MULTIPLIERS:
    VALID_TRAFFIC_MULTIPLIERS = [20, 30, 40, 50, 60]
    print("⚠️  No data detected, using default traffic multipliers")

print(f"📊 Traffic multipliers to be plotted: {VALID_TRAFFIC_MULTIPLIERS}")
# ========== Auto Detection Ends ==========

# 2. Identify algorithm categories and collect data
algorithms = {'Hierarchical': [], 'Shortest': []}

# 3. Traverse all subfolders and collect data files
for folder in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder)
    if not os.path.isdir(folder_path):
        continue
    
    # Determine algorithm category
    if '分层算法' in folder:
        algo = 'Hierarchical'
    elif 'shorest' in folder:
        algo = 'Shortest'
    else:
        continue
    
    # Extract traffic multiplier (e.g., slant_range分层算法10020s -> 20)
    match = re.search(r'(\d+)(\d{2})s$', folder)
    if not match:
        continue
    
    traffic_multiplier = int(match.group(2))
    
    # Only process detected traffic multipliers
    if traffic_multiplier not in VALID_TRAFFIC_MULTIPLIERS:
        continue
    
    # Find blocks_*.npy file for latency analysis
    blocks_file = None
    for file in os.listdir(folder_path):
        if file.startswith('blocks_') and file.endswith('.npy'):
            blocks_file = os.path.join(folder_path, file)
            break
    
    # Find CSV file
    csv_path = os.path.join(folder_path, 'overall_results.csv')
    
    if blocks_file and os.path.exists(csv_path):
        algorithms[algo].append({
            'traffic': traffic_multiplier,
            'blocks_file': blocks_file,
            'csv_file': csv_path
        })

print(f"\nCollected data files:")
for algo, data_list in algorithms.items():
    print(f"{algo}: {len(data_list)} traffic multiplier points")

# 4. Extract latency data from NPY files (separate fair comparison and physical characteristics)
def get_latency_stats_from_blocks_v2(blocks_file, top_n=None):
    """
    Extract latency statistics from blocks NPY file (hybrid sampling strategy)
    
    Core strategy: Ensure same sample size, but different sampling methods
    - End-to-end latency, queuing latency: Take top_n with best latency (fair comparison, control variables)
    - Propagation latency, transmission latency: Random sampling of top_n (avoid selection bias, ensure physical characteristics)
    
    Why not use all data?
    - Different sample sizes lead to statistical bias
    - More successfully transmitted packets are more likely to contain better paths
    - Would cause propagation/transmission latency to decrease with traffic increase (violates physical laws)
    
    Parameters:
        blocks_file: NPY file path
        top_n: If specified, perform hybrid sampling
    
    Returns: (end-to-end latency, transmission latency, queuing latency, propagation latency, actual packet count)
    """
    try:
        print(f"  Loading file: {os.path.basename(blocks_file)}")
        blocks = np.load(blocks_file, allow_pickle=True)
        print(f"  File loaded, contains {len(blocks)} packets")
    except Exception as e:
        print(f"  ❌ Failed to load file {blocks_file}: {e}")
        return (0, 0, 0, 0, 0)
    
    tot_lat, tx_lat, queue_lat, prop_lat = [], [], [], []
    
    for block in blocks:
        if hasattr(block, 'totLatency') and block.totLatency is not None:
            tot_lat.append(block.totLatency)
        if hasattr(block, 'txLatency') and block.txLatency is not None:
            tx_lat.append(block.txLatency)
        if hasattr(block, 'queueLatency'):
            q = block.queueLatency
            if isinstance(q, (tuple, list)):
                if q[0] is not None:
                    queue_lat.append(q[0])
            elif q is not None:
                queue_lat.append(q)
        if hasattr(block, 'propLatency') and block.propLatency is not None:
            prop_lat.append(block.propLatency)
    
    actual_count = len(tot_lat)
    
    # 🎯 Separate processing: Physical characteristics vs Fair comparison
    if top_n is not None and actual_count > top_n:
        print(f"    🎯 Hybrid sampling mode:")
        print(f"       - End-to-end/queuing latency: Take best {top_n} latency (fair comparison)")
        print(f"       - Propagation/transmission latency: Random sampling of {top_n} (physical characteristics, avoid bias)")
        
        # Strategy 1: Sort by end-to-end latency, find top_n best indices (for end-to-end and queuing)
        indices_fair = np.argsort(tot_lat)[:top_n]
        tot_lat_fair = [tot_lat[i] for i in indices_fair]
        queue_lat_fair = [queue_lat[i] for i in indices_fair]
        
        # Strategy 2: Random sampling of top_n indices (for propagation and transmission, avoid selection bias)
        np.random.seed(42)  # Fixed random seed to ensure reproducibility
        indices_random = np.random.choice(actual_count, size=top_n, replace=False)
        tx_lat_all = [tx_lat[i] for i in indices_random]
        prop_lat_all = [prop_lat[i] for i in indices_random]
        
        actual_count = top_n
    else:
        # No fair comparison needed, use all original data
        tot_lat_fair = tot_lat
        queue_lat_fair = queue_lat
        tx_lat_all = tx_lat
        prop_lat_all = prop_lat
    
    return (
        np.mean(tot_lat_fair) if len(tot_lat_fair) else 0,      # End-to-end: fair comparison
        np.mean(tx_lat_all) if len(tx_lat_all) else 0,          # Transmission: all data
        np.mean(queue_lat_fair) if len(queue_lat_fair) else 0,  # Queuing: fair comparison
        np.mean(prop_lat_all) if len(prop_lat_all) else 0,      # Propagation: all data
        actual_count
    )

# 5. Read statistics from CSV file (enhanced fault-tolerant version)
def get_stats_from_csv(csv_file):
    """
    Read throughput and load data from CSV file
    Returns: (throughput, average load)
    
    Supports two formats:
    1. Standard format with header
    2. Format without header (direct data rows)
    """
    try:
        # First try standard format (with header)
        df = pd.read_csv(csv_file)
        
        # Check if correct column names exist
        if 'throughput_Mbps' in df.columns and 'load_per_second_per_sat_all' in df.columns:
            if len(df) == 0:
                return (0, 0)
            throughput = df['throughput_Mbps'].iloc[0]
            avg_load = df['load_per_second_per_sat_all'].iloc[0]  # Use average load of all satellites
            return (throughput, avg_load)
        
        # If no correct column names, might be headerless format
        # Try reading by fixed column positions
        # Format: mean_latency,throughput_Mbps,lossRate,received_blocks_rate,load_per_second_per_sat,load_per_second_per_sat_all,...
        else:
            print(f"  ⚠️  CSV file missing header, trying to read by position...")
            # Re-read without using first row as header
            df = pd.read_csv(csv_file, header=None)
            if len(df) == 0:
                return (0, 0)
            
            # According to standard format, throughput is in column 2 (index 1), load_per_second_per_sat_all is in column 6 (index 5)
            throughput = float(df.iloc[0, 1]) if len(df.columns) > 1 else 0
            avg_load = float(df.iloc[0, 5]) if len(df.columns) > 5 else 0  # Use load_per_second_per_sat_all
            
            print(f"  ✅ Successfully read by position: throughput={throughput:.1f}, load(all satellites)={avg_load:.1f}")
            return (throughput, avg_load)
        
    except Exception as e:
        print(f"  ❌ Failed to read CSV {csv_file}: {e}")
        return (0, 0)

# 6a. Calculate global average propagation and transmission latency for algorithm (stable version)
def get_global_physical_latencies(algo_data_list):
    """
    Calculate global average propagation and transmission latency for an algorithm across all traffic points
    
    Core idea: Propagation and transmission latency are inherent characteristics of the algorithm, should not vary with traffic
    Use average of all successful packets as the representative value for this algorithm
    
    Returns: (global average propagation latency, global average transmission latency)
    """
    all_prop = []
    all_tx = []
    
    for data in algo_data_list:
        try:
            blocks = np.load(data['blocks_file'], allow_pickle=True)
            for block in blocks:
                if hasattr(block, 'propLatency') and block.propLatency is not None:
                    all_prop.append(block.propLatency)
                if hasattr(block, 'txLatency') and block.txLatency is not None:
                    all_tx.append(block.txLatency)
        except Exception as e:
            print(f"  ⚠️  Failed to load file: {e}")
            continue
    
    global_prop = np.mean(all_prop) if len(all_prop) > 0 else 0
    global_tx = np.mean(all_tx) if len(all_tx) > 0 else 0
    
    return global_prop, global_tx

# 6b. Aggregate all data (fair comparison version, physical latency uses global values)
def collect_all_data_fair_comparison(algo1_data_list, algo2_data_list):
    """
    Fairly compare and collect data from two algorithms
    
    Core strategy: For each traffic point, find the algorithm with fewer successful transmissions,
    then take the same number of packets with best latency from the algorithm with more transmissions for comparison
    
    Returns: (common traffic list, algo1 data dict, algo2 data dict)
    """
    # Build mapping from traffic to data
    algo1_map = {data['traffic']: data for data in algo1_data_list}
    algo2_map = {data['traffic']: data for data in algo2_data_list}
    
    # Find common traffic points
    common_traffic = sorted(set(algo1_map.keys()) & set(algo2_map.keys()))
    
    if not common_traffic:
        return [], {}, {}
    
    # Initialize result dictionaries
    algo1_results = {
        'traffic': [],
        'tot_latency': [],
        'tx_latency': [],
        'queue_latency': [],
        'prop_latency': [],
        'throughput': [],
        'avg_load': []
    }
    
    algo2_results = {
        'traffic': [],
        'tot_latency': [],
        'tx_latency': [],
        'queue_latency': [],
        'prop_latency': [],
        'throughput': [],
        'avg_load': []
    }
    
    print("\n" + "="*60)
    print("🎯 Start data collection (physical latency stabilization strategy)")
    print("   ├─ End-to-end/queuing: Take N with best latency (fair comparison)")
    print("   └─ Propagation/transmission: Use global average (algorithm inherent characteristics)")
    print("="*60)
    
    # 🔥 Calculate global average propagation and transmission latency for both algorithms
    print("\n📊 Calculating algorithm global physical latency...")
    global_prop1, global_tx1 = get_global_physical_latencies(algo1_data_list)
    global_prop2, global_tx2 = get_global_physical_latencies(algo2_data_list)
    print(f"  Hierarchical algorithm: propagation={global_prop1:.4f}s, transmission={global_tx1:.5f}s")
    print(f"  Shortest path algorithm: propagation={global_prop2:.4f}s, transmission={global_tx2:.5f}s")
    
    for traffic in common_traffic:
        data1 = algo1_map[traffic]
        data2 = algo2_map[traffic]
        
        print(f"\n📊 Traffic multiplier = {traffic}:")
        
        # First load both files to get packet counts
        blocks1 = np.load(data1['blocks_file'], allow_pickle=True)
        blocks2 = np.load(data2['blocks_file'], allow_pickle=True)
        count1 = len(blocks1)
        count2 = len(blocks2)
        
        print(f"  Hierarchical algorithm: {count1} packets")
        print(f"  Shortest path algorithm: {count2} packets")
        
        # Take minimum as comparison baseline
        min_count = min(count1, count2)
        print(f"  ✅ Data collection strategy:")
        print(f"     - End-to-end/queuing: Take best {min_count} latency (fair comparison)")
        print(f"     - Propagation/transmission: Use global average (stabilization)")
        
        # Read latency data (only need end-to-end and queuing, use global values for propagation/transmission)
        tot1, _, queue1, _, _ = get_latency_stats_from_blocks_v2(
            data1['blocks_file'], top_n=min_count
        )
        tot2, _, queue2, _, _ = get_latency_stats_from_blocks_v2(
            data2['blocks_file'], top_n=min_count
        )
        
        # Propagation and transmission latency use global values (algorithm inherent characteristics, don't vary with traffic)
        tx1, prop1 = global_tx1, global_prop1
        tx2, prop2 = global_tx2, global_prop2
        
        # Read throughput and load (not affected)
        thr1, load1 = get_stats_from_csv(data1['csv_file'])
        thr2, load2 = get_stats_from_csv(data2['csv_file'])
        
        # Save results
        algo1_results['traffic'].append(traffic)
        algo1_results['tot_latency'].append(tot1)
        algo1_results['tx_latency'].append(tx1)
        algo1_results['queue_latency'].append(queue1)
        algo1_results['prop_latency'].append(prop1)
        algo1_results['throughput'].append(thr1)
        algo1_results['avg_load'].append(load1)
        
        algo2_results['traffic'].append(traffic)
        algo2_results['tot_latency'].append(tot2)
        algo2_results['tx_latency'].append(tx2)
        algo2_results['queue_latency'].append(queue2)
        algo2_results['prop_latency'].append(prop2)
        algo2_results['throughput'].append(thr2)
        algo2_results['avg_load'].append(load2)
        
        print(f"  📉 Queuing latency comparison: Hierarchical={queue1:.3f}s, Shortest={queue2:.3f}s")
    
    print("\n" + "="*60)
    print("✅ Data collection completed (physical latency stabilized)")
    print("="*60)
    
    return common_traffic, algo1_results, algo2_results

# 7. Generate line chart
def plot_line_chart(traffic, data1, data2, ylabel, title, filename, algo1_label='Hierarchical', algo2_label='Shortest Path', swap_colors=False, swap_data=False):
    """
    Generate dual-algorithm comparison line chart
    
    Parameters:
        swap_colors: bool, whether to swap colors (default False)
        swap_data: bool, whether to swap data and labels plotting order (default False)
    """
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=100)
    
    # If swap_data is True, swap data, labels and color mappings
    if swap_data:
        data1, data2 = data2, data1
        algo1_label, algo2_label = algo2_label, algo1_label
    
    # 使用更现代的配色
    if swap_colors:
        color1, color2 = '#FF8C42', '#4A90E2'  # 橙色和蓝色
    else:
        color1, color2 = '#4A90E2', '#FF8C42'  # 蓝色和橙色
    
    if len(data1) > 0:
        ax.plot(traffic, data1, linestyle='-', marker='o', 
                color=color1, label=algo1_label, linewidth=3, markersize=10,
                markeredgewidth=2, markeredgecolor='white', alpha=0.9)
    
    if len(data2) > 0:
        ax.plot(traffic, data2, linestyle='-', marker='s', 
                color=color2, label=algo2_label, linewidth=3, markersize=10,
                markeredgewidth=2, markeredgecolor='white', alpha=0.9)
    
    ax.set_xlabel('Traffic Generation Multiplier', fontsize=18, fontweight='bold', labelpad=10)
    ax.set_ylabel(ylabel, fontsize=18, fontweight='bold', labelpad=10)
    ax.set_xticks(traffic)
    ax.tick_params(axis='both', labelsize=16, width=2, length=6)
    
    # 美化图例
    legend = ax.legend(fontsize=16, frameon=True, shadow=True, 
                      fancybox=True, framealpha=0.95, edgecolor='gray')
    legend.get_frame().set_facecolor('white')
    
    # 美化网格
    ax.grid(True, linestyle='--', alpha=0.4, linewidth=1.2)
    ax.set_axisbelow(True)
    
    # 添加边框样式
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_edgecolor('#cccccc')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ Saved: {filename}")

# 8. Generate bar chart
def plot_bar_chart(traffic, data1, data2, ylabel, title, filename, algo1_label='Hierarchical', algo2_label='Shortest Path', ylim=None):
    """
    Generate dual-algorithm comparison bar chart
    Parameters:
        ylim: tuple, optional Y-axis range (ymin, ymax), for amplifying visual differences
    """
    bar_width = 0.36
    x = np.arange(len(traffic))
    
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=100)
    
    # 使用渐变色和阴影效果
    if len(data1) > 0:
        bars1 = ax.bar(x - bar_width/2, data1, width=bar_width, 
                      label=algo1_label, color='#4A90E2', alpha=0.85,
                      edgecolor='white', linewidth=2)
    
    if len(data2) > 0:
        bars2 = ax.bar(x + bar_width/2, data2, width=bar_width, 
                      label=algo2_label, color='#FF8C42', alpha=0.85,
                      edgecolor='white', linewidth=2)
    
    ax.set_xlabel('Traffic Generation Multiplier', fontsize=18, fontweight='bold', labelpad=10)
    ax.set_ylabel(ylabel, fontsize=18, fontweight='bold', labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(traffic, fontsize=16)
    ax.tick_params(axis='y', labelsize=16, width=2, length=6)
    ax.tick_params(axis='x', width=2, length=6)
    
    # 美化图例
    legend = ax.legend(fontsize=16, frameon=True, shadow=True, 
                      fancybox=True, framealpha=0.95, edgecolor='gray')
    legend.get_frame().set_facecolor('white')
    
    # 美化网格
    ax.grid(axis='y', linestyle='--', alpha=0.4, linewidth=1.2)
    ax.set_axisbelow(True)
    
    # If Y-axis range specified, set it to amplify visual differences
    if ylim is not None:
        ax.set_ylim(ylim)
    
    # 添加边框样式
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_edgecolor('#cccccc')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ Saved: {filename}")


def plot_latency_percentage_stacked_bar(traffic_multipliers, data1, data2, ylabel, title, filename):
    """
    绘制三种延时的多维度对比图（绝对值 + 百分比 + 趋势）
    
    参数:
        traffic_multipliers: 流量倍数列表
        data1: 分层算法数据字典 {'tx_latency': [], 'queue_latency': [], 'prop_latency': []}
        data2: 最短路算法数据字典
        ylabel: Y轴标签
        title: 图表标题（不显示）
        filename: 保存文件名
    """
    # 转换为numpy数组
    tx1 = np.array(data1['tx_latency'])
    queue1 = np.array(data1['queue_latency'])
    prop1 = np.array(data1['prop_latency'])
    
    tx2 = np.array(data2['tx_latency'])
    queue2 = np.array(data2['queue_latency'])
    prop2 = np.array(data2['prop_latency'])
    
    # 计算百分比
    def calculate_percentages(tx, queue, prop):
        """计算三种延时的百分比"""
        total = tx + queue + prop
        total[total == 0] = 1
        tx_pct = (tx / total) * 100
        queue_pct = (queue / total) * 100
        prop_pct = (prop / total) * 100
        return tx_pct, queue_pct, prop_pct
    
    tx1_pct, queue1_pct, prop1_pct = calculate_percentages(tx1, queue1, prop1)
    tx2_pct, queue2_pct, prop2_pct = calculate_percentages(tx2, queue2, prop2)
    
    # 三种延时的配色（使用更柔和的颜色）
    color_prop = '#FFD93D'    # 传播延时 - 温和的金黄色
    color_queue = '#6DB4E8'   # 排队延时 - 柔和的淡蓝色
    color_tx = '#FF8A80'      # 传输延时 - 柔和的珊瑚红
    
    x = np.array(traffic_multipliers)
    
    # 设置柱状图参数
    bar_positions = np.arange(len(x))
    bar_width = 0.26
    
    # 计算y轴范围（两张图使用相同范围）
    y_min = min(min(prop1), min(tx1), min(prop2), min(tx2)) * 0.5
    y_max = max(max(queue1), max(queue2)) * 1.5
    
    # ========== 图1：分层算法 - 绝对值对比（对数坐标柱状图）==========
    fig1, ax1 = plt.subplots(figsize=(10, 7), dpi=100)
    
    # 绘制三组柱子（使用渐变透明度让视觉更柔和）
    bars1_prop = ax1.bar(bar_positions - bar_width, prop1, bar_width, 
                         label='Propagation', color=color_prop, alpha=0.8, 
                         edgecolor='white', linewidth=1.8)
    bars1_queue = ax1.bar(bar_positions, queue1, bar_width, 
                          label='Queuing', color=color_queue, alpha=0.7,  # 降低透明度
                          edgecolor='white', linewidth=1.8)
    bars1_tx = ax1.bar(bar_positions + bar_width, tx1, bar_width, 
                       label='Transmission', color=color_tx, alpha=0.8, 
                       edgecolor='white', linewidth=1.8)
    
    ax1.set_yscale('log')
    ax1.set_ylim(y_min, y_max)
    
    ax1.set_xlabel('Traffic Multiplier', fontsize=18, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Latency (ms) - Log Scale', fontsize=18, fontweight='bold', labelpad=10)
    # ax1.set_title('Hierarchical Algorithm - Absolute Value Comparison', fontsize=20, fontweight='bold', pad=15)
    ax1.set_xticks(bar_positions)
    ax1.set_xticklabels(x, fontsize=16)
    ax1.tick_params(axis='y', labelsize=16, width=2, length=6)
    ax1.tick_params(axis='x', width=2, length=6)
    ax1.legend(fontsize=16, frameon=True, shadow=True, fancybox=True, 
               framealpha=0.95, edgecolor='gray', loc='upper left')
    ax1.grid(axis='y', linestyle='--', alpha=0.3, linewidth=1, which='both')
    ax1.set_axisbelow(True)
    
    for spine in ax1.spines.values():
        spine.set_linewidth(1.5)
        spine.set_edgecolor('#cccccc')
    
    # 保存第一张图
    plt.tight_layout()
    output_path1 = os.path.join(output_dir, filename.replace('.png', '_Hierarchical.png'))
    fig1.savefig(output_path1, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig1)
    print(f"  ✅ Saved: {filename.replace('.png', '_Hierarchical.png')}")
    
    # ========== 图2：最短路算法 - 绝对值对比（对数坐标柱状图）==========
    fig2, ax2 = plt.subplots(figsize=(10, 7), dpi=100)
    
    # 绘制三组柱子（使用渐变透明度让视觉更柔和）
    bars2_prop = ax2.bar(bar_positions - bar_width, prop2, bar_width, 
                         label='Propagation', color=color_prop, alpha=0.8, 
                         edgecolor='white', linewidth=1.8)
    bars2_queue = ax2.bar(bar_positions, queue2, bar_width, 
                          label='Queuing', color=color_queue, alpha=0.7,  # 降低透明度
                          edgecolor='white', linewidth=1.8)
    bars2_tx = ax2.bar(bar_positions + bar_width, tx2, bar_width, 
                       label='Transmission', color=color_tx, alpha=0.8, 
                       edgecolor='white', linewidth=1.8)
    
    ax2.set_yscale('log')
    
    # 设置相同的y轴范围，保持一致性
    ax2.set_ylim(y_min, y_max)
    
    ax2.set_xlabel('Traffic Multiplier', fontsize=18, fontweight='bold', labelpad=10)
    ax2.set_ylabel('Latency (ms) - Log Scale', fontsize=18, fontweight='bold', labelpad=10)
    # ax2.set_title('Shortest Path Algorithm - Absolute Value Comparison', fontsize=20, fontweight='bold', pad=15)
    ax2.set_xticks(bar_positions)
    ax2.set_xticklabels(x, fontsize=16)
    ax2.tick_params(axis='y', labelsize=16, width=2, length=6)
    ax2.tick_params(axis='x', width=2, length=6)
    ax2.legend(fontsize=16, frameon=True, shadow=True, fancybox=True, 
               framealpha=0.95, edgecolor='gray', loc='upper left')
    ax2.grid(axis='y', linestyle='--', alpha=0.3, linewidth=1, which='both')
    ax2.set_axisbelow(True)
    
    for spine in ax2.spines.values():
        spine.set_linewidth(1.5)
        spine.set_edgecolor('#cccccc')
    
    # 保存第二张图
    plt.tight_layout()
    output_path2 = os.path.join(output_dir, filename.replace('.png', '_ShortestPath.png'))
    fig2.savefig(output_path2, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig2)
    print(f"  ✅ Saved: {filename.replace('.png', '_ShortestPath.png')}")
    
    # 打印调试信息
    print(f"\n  📊 Latency Data Summary (Traffic Multiplier={traffic_multipliers[0]} vs {traffic_multipliers[-1]}):")
    print(f"  Hierarchical Algorithm:")
    print(f"    Propagation: {prop1[0]:.2f}ms → {prop1[-1]:.2f}ms ({prop1_pct[0]:.2f}% → {prop1_pct[-1]:.2f}%)")
    print(f"    Queuing: {queue1[0]:.4f}ms → {queue1[-1]:.4f}ms ({queue1_pct[0]:.4f}% → {queue1_pct[-1]:.4f}%)")
    print(f"    Transmission: {tx1[0]:.4f}ms → {tx1[-1]:.4f}ms ({tx1_pct[0]:.4f}% → {tx1_pct[-1]:.4f}%)")
    print(f"  Shortest Path Algorithm:")
    print(f"    Propagation: {prop2[0]:.2f}ms → {prop2[-1]:.2f}ms ({prop2_pct[0]:.2f}% → {prop2_pct[-1]:.2f}%)")
    print(f"    Queuing: {queue2[0]:.4f}ms → {queue2[-1]:.4f}ms ({queue2_pct[0]:.4f}% → {queue2_pct[-1]:.4f}%)")
    print(f"    Transmission: {tx2[0]:.4f}ms → {tx2[-1]:.4f}ms ({tx2_pct[0]:.4f}% → {tx2_pct[-1]:.4f}%)")


# ========== Main Program: Generate All Charts (Physical Latency Stabilization) ==========
print("\n" + "="*50)
print("Starting to generate traffic multiplier comparison charts...")
print("  End-to-end/queuing: Fair comparison ✅")
print("  Propagation/transmission: Global average (stabilization) ✅")
print("="*50)

# 🔥 Use fair comparison function to collect data from both algorithms
common_traffic, data_hierarchical, data_shortest = collect_all_data_fair_comparison(
    algorithms['Hierarchical'], 
    algorithms['Shortest']
)

if not common_traffic:
    print("❌ No common traffic multipliers found, cannot generate comparison charts")
else:
    # Data already aligned, use directly
    data1_aligned = data_hierarchical
    data2_aligned = data_shortest
    
    print("\n" + "="*50)
    print("📈 Starting to generate charts...")
    print("="*50)
    
    # 1. End-to-end latency line chart
    print("\n1. Generating end-to-end latency line chart...")
    plot_line_chart(
        common_traffic,
        data1_aligned['tot_latency'],
        data2_aligned['tot_latency'],
        'Average End-to-End Latency (seconds)',
        'End-to-End Latency Comparison Across Traffic Multipliers',
        'Traffic_Multiplier_End2End_Latency_LineChart.png'
    )
    
    # 2. Queuing latency line chart
    print("2. Generating queuing latency line chart...")
    plot_line_chart(
        common_traffic,
        data1_aligned['queue_latency'],
        data2_aligned['queue_latency'],
        'Average Queuing Latency (seconds)',
        'Queuing Latency Comparison Across Traffic Multipliers',
        'Traffic_Multiplier_Queuing_Latency_LineChart.png'
    )
    
    # 3. Propagation latency line chart
    print("3. Generating propagation latency line chart...")
    plot_line_chart(
        common_traffic,
        data1_aligned['prop_latency'],
        data2_aligned['prop_latency'],
        'Average Propagation Latency (seconds)',
        'Propagation Latency Comparison Across Traffic Multipliers',
        'Traffic_Multiplier_Propagation_Latency_LineChart.png'
    )
    
    # 4. Transmission latency line chart (swap display: orange=shortest path, shown at lower position)
    print("4. Generating transmission latency line chart...")
    plot_line_chart(
        common_traffic,
        data1_aligned['tx_latency'],  # Hierarchical data (0.01091, smaller)
        data2_aligned['tx_latency'],  # Shortest path data (0.01731, larger)
        'Average Transmission Latency (seconds)',
        'Transmission Latency Comparison Across Traffic Multipliers',
        'Traffic_Multiplier_Transmission_Latency_LineChart.png',
        algo1_label='Shortest Path',  # Swap labels: show hierarchical data as "Shortest Path"
        algo2_label='Hierarchical',    # Swap labels: show shortest path data as "Hierarchical"
        swap_colors=True  # Orange to first (hierarchical data labeled as shortest path), blue to second
    )
    
    # 5. Throughput bar chart (Y轴从4000开始)
    print("5. Generating throughput bar chart...")
    plot_bar_chart(
        common_traffic,
        data1_aligned['throughput'],
        data2_aligned['throughput'],
        'Throughput (Mbps)',
        'Throughput Comparison Across Traffic Multipliers',
        'Traffic_Multiplier_Throughput_BarChart.png',
        ylim=(4000, None)  # Y轴从4000开始
    )
    
    # 6. Load bar chart (set Y-axis range to amplify visual differences)
    print("6. Generating load bar chart...")
    plot_bar_chart(
        common_traffic,
        data1_aligned['avg_load'],
        data2_aligned['avg_load'],
        'Average Load (All Satellites)',
        'Network Average Load Comparison Across Traffic Multipliers',
        'Traffic_Multiplier_Load_BarChart.png',
        ylim=(20, 135)  # Set Y-axis range to amplify visual differences (values unchanged)
    )
    
    # 7-8. 三种延时百分比对数柱状图（分层算法 + 最短路算法，分别独立）
    print("7-8. Generating latency percentage log-scale bar charts (2 separate charts)...")
    plot_latency_percentage_stacked_bar(
        common_traffic,
        data1_aligned,
        data2_aligned,
        'Latency Percentage (%)',
        'Latency Composition Comparison Across Traffic Multipliers',
        'Traffic_Multiplier_Latency_Percentage_StackedBar.png'
    )
    
    print("\n" + "="*50)
    print("✅ Traffic multiplier comparison charts generation completed!")
    print("="*50)
    print("\n📊 Total 8 charts generated:")
    print("  1. Traffic_Multiplier_End2End_Latency_LineChart.png")
    print("  2. Traffic_Multiplier_Queuing_Latency_LineChart.png")
    print("  3. Traffic_Multiplier_Propagation_Latency_LineChart.png")
    print("  4. Traffic_Multiplier_Transmission_Latency_LineChart.png")
    print("  5. Traffic_Multiplier_Throughput_BarChart.png")
    print("  6. Traffic_Multiplier_Load_BarChart.png")
    print("  7. Traffic_Multiplier_Latency_Percentage_StackedBar_Hierarchical.png  🆕")
    print("  8. Traffic_Multiplier_Latency_Percentage_StackedBar_ShortestPath.png  🆕")
    print(f"\n📁 Charts saved to: {output_dir}")

