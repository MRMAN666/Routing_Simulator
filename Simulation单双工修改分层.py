import time
import pandas as pd
import math
import random
import numpy as np
import geopy.distance
import matplotlib.pyplot as plt
import matplotlib
import simpy
import numba
import networkx as nx
from PIL import Image
from scipy.optimize import linear_sum_assignment
import os
from Area import *
import itertools
import plotly.graph_objects as go
import plotly.express as px
import pickle
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


global LOAD_THRESHOLD
global liuliang_beishu
global beishu
global fasong
min_GTnumber = 9
max_GTnumber = 10
movement = 3
#100
liuliang_beishu = 30
# 网关上行速率倍数
liuliang_beishu_UP = 100
# 卫星下行速率倍数
liuliang_beishu_down = 100
# 数据包大小的调整倍数  30
beishu = 30
# 卫星最大数据包容量
LOAD_THRESHOLD = 10000000
W = 'dataRate'
# 数据包传输的最大时间超过丢弃
MAX_BLOCK_TRANSMIT_TIME = 200
# 分层的出入口卫星对的最大负载设置
LOAD_layer = 500 
K = 'shorest'
K = '分层算法'
# 卫星间的链路的传输速率 
ISL = 3
simulation_time = 12 # 数据包的仿真时间）

###############################################################################
#################################    Simpy    #################################
###############################################################################

receivedDataBlocks = []
createdBlocks = []
# 每秒成功传输的数据包统计 {秒数: 数量}
packets_per_second = {}
# seed = np.random.seed(1)
generating_new_blocks = True

upGSLRates = []
downGSLRates = []
interRates = []
intraRate = []

link_direction = {}  # key: (小ID, 大ID), value: 'idle'/'A2B'/'B2A'

# 优化的半双工状态管理 - 提高吞吐量至全双工的50%
simple_half_duplex_state = {}  # key: link_key, value: {'current_sender': str, 'packet_count': int, 'waiters': set, 'last_switch_time': float}
MAX_PACKETS_PER_TURN = 500  # 增加每轮包数，减少切换频率，提高吞吐量
MIN_SWITCH_INTERVAL = 0.1  # 减少最小切换间隔，提高响应速度
WAIT_TIME = 0.001  # 极短的等待时间(1ms)，减少性能损失

def get_link_key(nodeA_id, nodeB_id):
    """生成标准化的链路键"""
    id_a, id_b = str(nodeA_id), str(nodeB_id)
    return (min(id_a, id_b), max(id_a, id_b))

def has_data_to_send(sender_id, receiver_id):
    """检查发送方是否有数据要发送给接收方（需要在实际应用中实现）"""
    # 这是一个占位符函数，实际使用时需要根据具体的发送缓冲区来实现
    # 这里返回True作为默认值，实际代码中会传入具体的has_data参数
    return True

def can_send_packet(sender_id, receiver_id, has_data_to_send=True, current_time=0):
    """
    改进的半双工检查逻辑 - 智能切换
    
    改进点：
    1. 智能切换：只有在对方确实需要发送时才强制切换
    2. 时间约束：防止频繁切换
    3. 等待队列：跟踪等待发送的节点
    4. 健壮性：增强错误处理
    """
    # 没有数据直接返回False
    if not has_data_to_send:
        return False
    
    link_key = get_link_key(sender_id, receiver_id)
    sender_str = str(sender_id)
    receiver_str = str(receiver_id)
    
    # 初始化链路状态
    if link_key not in simple_half_duplex_state:
        simple_half_duplex_state[link_key] = {
            'current_sender': None,
            'packet_count': 0,
            'waiters': set(),
            'last_switch_time': 0
        }
    
    state = simple_half_duplex_state[link_key]
    
    # 确保状态字典完整性
    if 'waiters' not in state:
        state['waiters'] = set()
    if 'last_switch_time' not in state:
        state['last_switch_time'] = 0
    
    # 链路空闲 - 直接分配
    if state['current_sender'] is None:
        state['current_sender'] = sender_str
        state['packet_count'] = 0
        state['waiters'].discard(sender_str)  # 从等待队列中移除
        return True
    
    # 当前发送方继续发送
    if state['current_sender'] == sender_str:
        # 检查是否需要强制切换
        should_switch = False
        
        # 情况1：达到包数限制且有其他节点等待（只有在有等待者时才切换）
        if state['packet_count'] >= MAX_PACKETS_PER_TURN and len(state['waiters']) > 0:
            should_switch = True
        
        # 情况2：达到更高的包数限制（绝对限制，防止饥饿）
        elif state['packet_count'] >= MAX_PACKETS_PER_TURN * 3:  # 增加绝对限制，减少强制切换
            should_switch = True
        
        # 情况3：时间过长且有等待者（放宽时间限制）
        elif (current_time - state['last_switch_time'] > MIN_SWITCH_INTERVAL * 50 and 
              len(state['waiters']) > 0):
            should_switch = True
        
        if should_switch:
            # 切换到等待队列中的第一个节点
            if len(state['waiters']) > 0:
                next_sender = next(iter(state['waiters']))
                state['current_sender'] = next_sender
                state['packet_count'] = 0
                state['waiters'].discard(next_sender)
                state['last_switch_time'] = current_time
                
                # 如果切换的目标就是当前请求者，允许发送
                if next_sender == sender_str:
                    return True
                else:
                    # 当前请求者加入等待队列
                    state['waiters'].add(sender_str)
                    return False
            else:
                # 没有等待者，释放链路
                state['current_sender'] = None
                state['packet_count'] = 0
                return False
        
        return True
    
    # 其他节点占用中 - 加入等待队列
    state['waiters'].add(sender_str)
    return False

def packet_sent(sender_id, receiver_id):
    """通知发送了一个包 - 增强版本"""
    try:
        link_key = get_link_key(sender_id, receiver_id)
        sender_str = str(sender_id)
        
        if link_key in simple_half_duplex_state:
            state = simple_half_duplex_state[link_key]
            
            # 只有当前发送方才能增加计数
            if state.get('current_sender') == sender_str:
                state['packet_count'] = state.get('packet_count', 0) + 1
            else:
                print(f"⚠️ 警告：节点 {sender_id} 不是当前发送方，无法记录包发送")
                
    except Exception as e:
        print(f"❌ packet_sent 错误: {e}")

def release_link(sender_id, receiver_id):
    """主动释放链路 - 增强版本"""
    try:
        link_key = get_link_key(sender_id, receiver_id)
        sender_str = str(sender_id)
        
        if link_key in simple_half_duplex_state:
            state = simple_half_duplex_state[link_key]
            
            # 只有当前发送方才能释放链路
            if state.get('current_sender') == sender_str:
                # 如果有等待者，切换给下一个
                if len(state.get('waiters', set())) > 0:
                    next_sender = next(iter(state['waiters']))
                    state['current_sender'] = next_sender
                    state['packet_count'] = 0
                    state['waiters'].discard(next_sender)
                    print(f"🔄 链路切换: {sender_id} -> {next_sender}")
                else:
                    # 没有等待者，完全释放
                    state['current_sender'] = None
                    state['packet_count'] = 0
                    #print(f"🔓 链路释放: {sender_id}")
            else:
                # 从等待队列中移除
                state.get('waiters', set()).discard(sender_str)
                
    except Exception as e:
        print(f"❌ release_link 错误: {e}")

def get_half_duplex_efficiency():
    """计算半双工链路效率统计"""
    if not simple_half_duplex_state:
        return {"efficiency": 0, "active_ratio": 0, "avg_packets_per_turn": 0}
    
    total_links = len(simple_half_duplex_state)
    active_links = 0
    total_packets = 0
    total_turns = 0
    
    for state in simple_half_duplex_state.values():
        if state.get('current_sender') is not None:
            active_links += 1
            packets = state.get('packet_count', 0)
            total_packets += packets
            if packets > 0:
                total_turns += 1
    
    active_ratio = active_links / total_links if total_links > 0 else 0
    avg_packets_per_turn = total_packets / total_turns if total_turns > 0 else 0
    efficiency = active_ratio * (avg_packets_per_turn / MAX_PACKETS_PER_TURN)
    
    return {
        "efficiency": efficiency,
        "active_ratio": active_ratio,
        "avg_packets_per_turn": avg_packets_per_turn,
        "total_packets": total_packets,
        "active_links": active_links,
        "total_links": total_links
    }

def check_opposite_data(sender_id, receiver_id, earth=None):
    """检查对方向是否有数据要发送"""
    if earth is None:
        return False
    
    try:
        # 查找接收方卫星
        receiver_sat = None
        for constellation in earth.constellations:
            for plane in constellation:
                for sat in plane.satellites:
                    if sat.ID == receiver_id:
                        receiver_sat = sat
                        break
                if receiver_sat:
                    break
            if receiver_sat:
                break
        
        if receiver_sat is None:
            return False
        
        # 检查接收方是否有向发送方发送的数据
        sender_str = str(sender_id)
        
        # 检查intra和inter缓冲区
        for buffer in receiver_sat.sendBufferSatsIntra + receiver_sat.sendBufferSatsInter:
            if buffer[2] == sender_id and len(buffer[1]) > 0:
                return True
                
        return False
    except Exception as e:
        print(f"❌ check_opposite_data 错误: {e}")
        return False

def test_half_duplex_functionality():
    """测试半双工功能的正确性"""
    print("\n🧪 开始半双工功能测试...")
    
    # 清空状态
    global simple_half_duplex_state
    simple_half_duplex_state = {}
    
    # 测试1: 基本链路分配
    print("\n📝 测试1: 基本链路分配")
    result = can_send_packet("sat1", "sat2", True, 0)
    print(f"   sat1 -> sat2: {result} (期望: True)")
    assert result == True
    
    # 测试2: 互斥访问
    print("\n📝 测试2: 互斥访问")
    result = can_send_packet("sat2", "sat1", True, 0)
    print(f"   sat2 -> sat1: {result} (期望: False, sat1占用中)")
    assert result == False
    
    # 测试3: 包计数
    print("\n📝 测试3: 包计数和切换")
    for i in range(MAX_PACKETS_PER_TURN):
        packet_sent("sat1", "sat2")
    print(f"   已发送 {MAX_PACKETS_PER_TURN} 个包")
    
    # 现在sat2请求发送
    result = can_send_packet("sat2", "sat1", True, 1)
    print(f"   sat2请求发送: {result} (sat2在等待队列)")
    
    # sat1尝试继续发送（应该被切换）
    result = can_send_packet("sat1", "sat2", True, 1)
    print(f"   sat1继续发送: {result} (期望切换给sat2)")
    assert result == False
    
    # 测试4: 链路释放
    print("\n📝 测试4: 链路释放")
    release_link("sat2", "sat1")  # sat2释放链路
    
    result = can_send_packet("sat1", "sat2", True, 2)
    print(f"   sat1重新请求: {result} (期望: True)")
    
    # 测试5: 打印统计
    print("\n📝 测试5: 统计信息")
    print_half_duplex_stats()
    
    print("\n✅ 半双工功能测试完成！")

def print_half_duplex_stats():
    """打印半双工统计信息 - 增强版本"""
    print(f"\n==== 半双工链路统计 ====")
    if not simple_half_duplex_state:
        print("没有活跃的链路")
        return
    
    active_links = 0
    total_packets = 0
    total_waiters = 0
    
    for link_key, state in simple_half_duplex_state.items():
        current_sender = state.get('current_sender')
        packet_count = state.get('packet_count', 0)
        waiters = state.get('waiters', set())
        last_switch_time = state.get('last_switch_time', 0)
        
        if current_sender is not None:
            active_links += 1
            total_packets += packet_count
            waiter_count = len(waiters)
            total_waiters += waiter_count
            
            print(f"🔗 链路 {link_key}:")
            print(f"   发送方: {current_sender}")
            print(f"   包数: {packet_count}/{MAX_PACKETS_PER_TURN}")
            print(f"   等待队列: {waiter_count} 个节点 {list(waiters) if waiters else '(空)'}")
            print(f"   上次切换时间: {last_switch_time:.2f}")
        elif waiters:
            # 空闲但有等待者的链路
            waiter_count = len(waiters)
            total_waiters += waiter_count
            print(f"⏳ 链路 {link_key}: 空闲，等待队列: {waiter_count} 个节点 {list(waiters)}")
    
    print(f"\n📊 统计摘要:")
    print(f"   活跃链路数: {active_links}/{len(simple_half_duplex_state)}")
    print(f"   总传输包数: {total_packets}")
    print(f"   总等待节点数: {total_waiters}")
    
    # 添加效率统计
    efficiency_stats = get_half_duplex_efficiency()
    print(f"\n📈 性能指标:")
    print(f"   链路利用率: {efficiency_stats['active_ratio']:.2%}")
    print(f"   平均每轮包数: {efficiency_stats['avg_packets_per_turn']:.1f}/{MAX_PACKETS_PER_TURN}")
    print(f"   总体效率: {efficiency_stats['efficiency']:.2%}")
    
    # 性能建议
    if efficiency_stats['efficiency'] < 0.4:
        print(f"💡 建议: 效率较低，考虑增加MAX_PACKETS_PER_TURN或减少WAIT_TIME")
    elif efficiency_stats['efficiency'] > 0.8:
        print(f"🚀 优秀: 半双工效率很高，接近理论值")
    
    # 检查是否有潜在问题
    if total_waiters > active_links * 2:
        print(f"⚠️  警告: 等待节点数过多，可能存在拥塞问题")
    
    if active_links == 0 and total_waiters > 0:
        print(f"❌ 异常: 有等待节点但无活跃链路，可能存在死锁")


def getBlockTransmissionStats(timeToSim, GTs, constellationType):
    '''
    General Block transmission stats
    '''
    allTransmissionTimes = []
    largestTransmissionTime = (0, None)
    mostHops = (0, None)
    queueLat = []
    txLat = []
    propLat = []
    latencies = [queueLat, txLat, propLat]
    blocks = []

    # 统计已接收数据包
    for block in receivedDataBlocks:
        time = block.getTotalTransmissionTime()
        hops = len(block.checkPoints)

        if largestTransmissionTime[0] < time:
            largestTransmissionTime = (time, block)
        if mostHops[0] < hops:
            mostHops = (hops, block)
        allTransmissionTimes.append(time)

        queueLat.append(block.getQueueTime()[0])
        txLat.append(block.txLatency)
        propLat.append(block.propLatency)

    # 统计所有产生的数据包
    all_queueLat = []
    all_txLat = []
    all_propLat = []
    for block in createdBlocks:
        all_queueLat.append(block.getQueueTime()[0])
        all_txLat.append(block.txLatency)
        all_propLat.append(block.propLatency)

    print(f"所有产生的数据包个数 for all blocks were {len(createdBlocks)}")
    if len(all_queueLat) == 0:
        print("没有产生数据包，无法统计时延")
        avg_queue = avg_tx = avg_prop = float('nan')
    else:
        avg_queue = np.mean(all_queueLat)
        avg_tx = np.mean(all_txLat)
        avg_prop = np.mean(all_propLat)
        print(f"Average 拥塞 time for all blocks were {avg_queue}")
        print(f"Average 传输 time for all blocks were {avg_tx}")
        print(f"Average 传播 time for all blocks were {avg_prop}")

    # 防止除零错误
    if len(createdBlocks) == 0:
        return None

    avgTime = np.mean(allTransmissionTimes)
    avgqueue =  np.mean(queueLat)
    avgtxLat =  np.mean(txLat)
    avgpropLat = np.mean(propLat)

    totalTime = sum(allTransmissionTimes)
    # 统计吞吐量
    total_bits = sum(block.size for block in receivedDataBlocks)
    throughput_Mbps = total_bits / (simulation_time) / 1e6  # 单位：Mbps
    lossRate = (len(createdBlocks) - len(receivedDataBlocks)) / len(createdBlocks)

    print(f"pathing: {K}")
    print("\n########## Results #########\n")
    print(f"The simulation took {timeToSim} seconds to run")
    print(f"A total of {len(createdBlocks)} data blocks were created")
    print(f"A total of {len(receivedDataBlocks)} data blocks were transmitted")
    print(f"A total of {len(createdBlocks) - len(receivedDataBlocks)} data blocks were stuck")
    print(f"Average time for all blocks were {avgTime}")
    print(f"Average 拥塞 time for all blocks were {avgqueue}")
    print(f"Average 传输 time for all blocks were {avgtxLat}")
    print(f"Average 传播 time for all blocks were {avgpropLat}")
    print(f"Average 丢包率 for all blocks were {(len(createdBlocks) - len(receivedDataBlocks)) / len(createdBlocks)}")
    print('Total latecies:\nQueue time: {}%\nTransmission time: {}%\nPropagation time: {}%'.format(
        '%.4f' % float(sum(queueLat) / totalTime * 100),
        '%.4f' % float(sum(txLat) / totalTime * 100),
        '%.4f' % float(sum(propLat) / totalTime * 100)))
    print(f"Throughput: {throughput_Mbps:.4f} Mbps")
    
    
    

    results = Results(finishedBlocks=blocks,
                      constellation=constellationType,
                      GTs=GTs,
                      meanTotalLatency=avgTime,
                      meanQueueLatency=np.mean(queueLat),
                      meanPropLatency=np.mean(propLat),
                      meanTransLatency=np.mean(txLat),
                      perQueueLatency=sum(queueLat) / totalTime * 100,
                      perPropLatency=sum(propLat) / totalTime * 100,
                      perTransLatency=sum(txLat) / totalTime * 100,
                      throughput=throughput_Mbps,
                      lossRate = lossRate
                      )

    return results


def print_data_stats(data, name):
    print(f"\n==== {name} 数据特性 ====")
    print(f"数据量: {len(data)}")
    print(f"最小值: {np.min(data)}")
    print(f"最大值: {np.max(data)}")
    print(f"均值: {np.mean(data)}")
    print(f"中位数: {np.median(data)}")
    print(f"标准差: {np.std(data)}")
    print(f"唯一值数量: {len(set(data))}")
    print(f"前10个数据: {data[:10]}")


def simProgress(simTimelimit, env):
    timeSteps = 100
    timeStepSize = simTimelimit / timeSteps
    progress = 1
    startTime = time.time()
    yield env.timeout(timeStepSize)
    while True:
        elapsedTime = time.time() - startTime
        estimatedTimeRemaining = elapsedTime * (timeSteps / progress) - elapsedTime
        print(
            "Simulation progress: {}% Estimated time remaining: {} seconds Current simulation time: {}".format(progress,
                                                                                                               int(estimatedTimeRemaining),
                                                                                                               env.now),
            end='\r')
        yield env.timeout(timeStepSize)
        progress += 1


###############################################################################
###############################    Constants    ###############################
###############################################################################

Re = 6378e3  # Radius of the earth [m]
G = 6.67259e-11  # Universal gravitational constant [m^3/kg s^2]
Me = 5.9736e24  # Mass of the earth
Te = 86164.28450576939  # Time required by Earth for 1 rotation
Vc = 299792458  # Speed of light [m/s]
k = 1.38e-23  # Boltzmann's constant
eff = 0.55  # Efficiency of the parabolic antenna


###############################################################################
###############################     Classes    ################################
###############################################################################


class Results:
    def __init__(self, finishedBlocks, constellation, GTs, meanTotalLatency, meanQueueLatency, meanTransLatency,
                    meanPropLatency, perQueueLatency, perPropLatency, perTransLatency, throughput,lossRate):
        self.GTs = GTs
        self.finishedBlocks = finishedBlocks
        self.constellation = constellation
        self.meanQueueLatency = meanQueueLatency
        self.meanPropLatency = meanPropLatency
        self.meanTransLatency = meanTransLatency
        self.perQueueLatency = perQueueLatency
        self.perPropLatency = perPropLatency
        self.perTransLatency = perTransLatency

        # 每个网关的吞吐量（throughput）
        # 每个网关的数据包平均端到端延时（meanTotallatency）
        # 每个网关的丢包率（loss rate）
        self.throughput = throughput
        self.meanTotalLatency = meanTotalLatency
        self.lossRate = lossRate

class BlocksForPickle:
    def __init__(self, block):
        self.size = 64800 * beishu  # size in bits
        self.ID = block.ID  # a string which holds the source id, destination id, and index of the block, e.g. "1_2_12"
        self.timeAtFull = block.timeAtFull  # the simulation time at which the block was full and was ready to be sent.
        self.creationTime = block.creationTime  # the simulation time at which the block was created.
        self.timeAtFirstTransmission = block.timeAtFirstTransmission  # the simulation time at which the block left the GT.
        self.checkPoints = block.checkPoints  # list of simulation reception times at node with the first entry being the reception time at first sat - can be expanded to include the sat IDs at each checkpoint
        self.checkPointsSend = block.checkPointsSend  # list of times after the block was sent at each node
        self.path = block.path
        self.queueLatency = block.queueLatency  # total time acumulated in the queues
        self.txLatency = block.txLatency  # total transmission time
        self.propLatency = block.propLatency  # total propagation latency
        self.totLatency = block.totLatency  # total latency


class RFlink:
    def __init__(self, frequency, bandwidth, maxPtx, aDiameterTx, aDiameterRx, pointingLoss, noiseFigure,
                 noiseTemperature, min_rate):
        self.f = frequency
        self.B = bandwidth
        self.maxPtx = maxPtx
        self.maxPtx_db = 10 * math.log10(self.maxPtx)
        self.Gtx = 10 * math.log10(eff * ((math.pi * aDiameterTx * self.f / Vc) ** 2))
        self.Grx = 10 * math.log10(eff * ((math.pi * aDiameterRx * self.f / Vc) ** 2))
        self.G = self.Gtx + self.Grx - 2 * pointingLoss
        self.No = 10 * math.log10(self.B * k) + noiseFigure + 10 * math.log10(
            290 + (noiseTemperature - 290) * (10 ** (-noiseFigure / 10)))
        self.GoT = 10 * math.log10(eff * ((math.pi * aDiameterRx * self.f / Vc) ** 2)) - noiseFigure - 10 * math.log10(
            290 + (noiseTemperature - 290) * (10 ** (-noiseFigure / 10)))
        self.min_rate = min_rate

    def __repr__(self):
        return '\n Carrier frequency = {} GHz\n Bandwidth = {} MHz\n Transmission power = {} W\n Gain per antenna: Tx {}  Rx {}\n Total antenna gain = {} dB\n Noise power = {} dBW\n G/T = {} dB/K'.format(
            self.f / 1e9,
            self.B / 1e6,
            self.maxPtx,
            '%.2f' % self.Gtx,
            '%.2f' % self.Grx,
            '%.2f' % self.G,
            '%.2f' % self.No,
            '%.2f' % self.GoT,
        )


class FSOlink:
    def __init__(self, data_rate, power, comm_range, weight):
        self.data_rate = data_rate
        self.power = power
        self.comm_range = comm_range
        self.weight = weight

    def __repr__(self):
        return '\n Data rate = {} Mbps\n Power = {} W\n Transmission range = {} km\n Weight = {} kg'.format(
            self.data_rate / 1e6,
            self.power,
            self.comm_range / 1e3,
            self.weight)


class OrbitalPlane:
    def __init__(self, ID, h, longitude, inclination, n_sat, min_elev, firstID, env):
        self.ID = ID  # A unique ID given to every orbital plane = index in Orbital_planes, string
        self.h = h  # Altitude of deployment
        self.longitude = longitude  # Longitude angle where is intersects equator [radians]
        self.inclination = math.pi / 2 - inclination  # Inclination of the orbit form [radians]
        self.n_sat = n_sat  # Number of satellites in plane
        self.period = 2 * math.pi * math.sqrt(
            (self.h + Re) ** 3 / (G * Me))  # Orbital period of the satellites in seconds
        self.v = 2 * math.pi * (h + Re) / self.period  # Orbital velocity of the satellites in m/s
        self.min_elev = math.radians(min_elev)  # Minimum elevation angle for ground comm.
        self.max_alpha = math.acos(Re * math.cos(self.min_elev) / (
                    self.h + Re)) - self.min_elev  # Maximum angle at the center of the Earth w.r.t. yaw
        self.max_beta = math.pi / 2 - self.max_alpha - self.min_elev  # Maximum angle at the satellite w.r.t. yaw
        self.max_distance_2_ground = Re * math.sin(self.max_alpha) / math.sin(
            self.max_beta)  # Maximum distance to a servable ground station

        # Adding satellites
        self.first_sat_ID = firstID  # Unique ID of the first satellite in the orbital plane

        self.sats = []  # List of satellites in the orbital plane
        for i in range(n_sat):
            self.sats.append(
                Satellite(self.first_sat_ID + str(i), int(self.ID), int(i), self.h, self.longitude, self.inclination,
                          self.n_sat, env))

        self.last_sat_ID = self.first_sat_ID + str(
            len(self.sats) - 1)  # Unique ID of the last satellite in the orbital plane

    def __repr__(self):
        return '\nID = {}\n altitude= {} km\n longitude= {} deg\n inclination= {} deg\n number of satellites= {}\n period= {} hours\n satellite speed= {} km/s'.format(
            self.ID,
            self.h / 1e3,
            '%.2f' % math.degrees(self.longitude),
            '%.2f' % math.degrees(self.inclination),
            '%.2f' % self.n_sat,
            '%.2f' % (self.period / 3600),
            '%.2f' % (self.v / 1e3))

    def rotate(self, delta_t):
        """
        Rotates the orbit according to the elapsed time by adjusting the longitude. The amount the longitude is adjusted
        is based on the fraction the elapsed time makes up of the time it takes the Earth to complete a full rotation.
        """

        # Change in longitude and phi due to Earth's rotation
        self.longitude = self.longitude + 2 * math.pi * delta_t / Te
        self.longitude = self.longitude % (2 * math.pi)
        # Rotating every satellite in the orbital plane
        for sat in self.sats:
            sat.rotate(delta_t, self.longitude, self.period)


class Satellite:
    def __init__(self, ID, in_plane, i_in_plane, h, longitude, inclination, n_sat, env, quota=500, power=10):
        self.ID = ID  # A unique ID given to every satellite
        self.in_plane = in_plane  # Orbital plane where the satellite is deployed
        self.i_in_plane = i_in_plane  # Index in orbital plane
        self.quota = quota  # Quota of the satellite
        self.h = h  # Altitude of deployment
        self.power = power  # Transmission power
        self.minElevationAngle = 30  # Value is taken from NGSO constellation design chapter.
      
        # Spherical Coordinates before inclination (r,theta,phi)
        self.r = Re + self.h
        self.theta = 2 * math.pi * self.i_in_plane / n_sat
        self.phi = longitude
   
        # 设置画负载图的历经此卫星的最大负载
        self.max_load = 0

        # Inclination of the orbital plane
        self.inclination = inclination
        # Cartesian coordinates  (x,y,z)
        self.x = self.r * (
                    math.sin(self.theta) * math.cos(self.phi) - math.cos(self.theta) * math.sin(self.phi) * math.sin(
                self.inclination))
        self.y = self.r * (
                    math.sin(self.theta) * math.sin(self.phi) + math.cos(self.theta) * math.cos(self.phi) * math.sin(
                self.inclination))
        self.z = self.r * math.cos(self.theta) * math.cos(self.inclination)

        self.polar_angle = self.theta  # Angle within orbital plane [radians]
        self.latitude = math.asin(self.z / self.r)  # latitude corresponding to the satellite
        # longitude corresponding to satellite
        if self.x > 0:
            self.longitude = math.atan(self.y / self.x)
        elif self.x < 0 and self.y >= 0:
            self.longitude = math.pi + math.atan(self.y / self.x)
        elif self.x < 0 and self.y < 0:
            self.longitude = math.atan(self.y / self.x) - math.pi
        elif self.y > 0:
            self.longitude = math.pi / 2
        elif self.y < 0:
            self.longitude = -math.pi / 2
        else:
            self.longitude = 0

        self.waiting_list = {}
        self.applications = []
        self.n_sat = n_sat

        # downlink params
        f = 20e9  # Carrier frequency GEO to ground (Hz)
        B = 500e6  # Maximum bandwidth
        maxPtx = 10  # Maximum transmission power in W
        Adtx = 0.26  # Transmitter antenna diameter in m
        Adrx = 0.33  # Receiver antenna diameter in m
        pL = 0.3  # Pointing loss in dB
        Nf = 1.5  # Noise figure in dB
        Tn = 50  # Noise temperature in K
        min_rate = 10e3  # Minimum rate in kbps
        self.ngeo2gt = RFlink(f, B, maxPtx, Adtx, Adrx, pL, Nf, Tn, min_rate)
        self.downRate = 0

        # simpy
        self.env = env
        self.sendBufferGT = ([env.event()], [])  # ([self.env.event()], [DataBlock(0, 0, "0", 0)])
        self.sendBlocksGT = []  # env.process(self.sendBlock())  # simpy processes which send the data blocks
        self.sats = []
        self.linkedGT = None
        self.load_per_second = []
        # 设置卫星的最大队列长度
        #self.env.process(self.record_load_process(self.env, simulation_time+2))
        # 启动监控进程
        self.env.process(self.monitor_sat_queue(env, interval=1))
        self.GTDist = None
        # list of data blocks waiting on their propagation delay.
        self.tempBlocks = []  # This list is used to so the block can have their paths changed when the constellation is moved

        self.intraSats = []
        self.interSats = []
        self.sendBufferSatsIntra = []
        self.sendBufferSatsInter = []
        self.sendBlocksSatsIntra = []
        self.sendBlocksSatsInter = []
        self.newBuffer = [False]
        self.in_Area = None  # 存放区域的ID
        self.area_id = None

        self.max_queue_length = 100  # 默认值，后续可调整

        self.dropped_blocksbyoverflow = 0
        self.dropped_blocksbytime = 0
        self.dropped_blocksbynoway = 0

        self.dropped_blocks = self.dropped_blocksbynoway + self.dropped_blocksbytime + self.dropped_blocksbyoverflow

    def maxSlantRange(self):
        """
        Maximum distance from satellite to edge of coverage area is calculated using the following formula:
        D_max(minElevationAngle, h) = sqrt(Re**2*sin**2(minElevationAngle) + 2*Re*h + h**2) - Re*sin(minElevationAngle)
        This formula is based on the NGSO constellation design chapter page 16.
        """
        eps = math.radians(self.minElevationAngle)

        distance = math.sqrt((Re + self.h) ** 2 - (Re * math.cos(eps)) ** 2) - Re * math.sin(eps)

        return distance

    @property
    def queue_length(self):
        total = 0
        # 地面站相关缓冲区
        if hasattr(self, 'sendBufferGT') and isinstance(self.sendBufferGT, (list, tuple)):
            total += sum(1 for x in self.sendBufferGT[1] if x is not None)
        # 星间转发缓冲区（Intra）
        if hasattr(self, 'sendBufferSatsIntra'):
            for buf in self.sendBufferSatsIntra:
                if isinstance(buf, (list, tuple)) and len(buf) > 1:
                    total += sum(1 for x in buf[1] if x is not None)
        # 星间转发缓冲区（Inter）
        if hasattr(self, 'sendBufferSatsInter'):
            for buf in self.sendBufferSatsInter:
                if isinstance(buf, (list, tuple)) and len(buf) > 1:
                    total += sum(1 for x in buf[1] if x is not None)
        return total

    def __repr__(self):
        return '\nID = {}\n orbital plane= {}, index in plane= {}, h={}\n pos r = {}, pos theta = {},' \
               ' pos phi = {},\n pos x= {}, pos y= {}, pos z= {}\n inclination = {}\n polar angle = {}' \
               '\n latitude = {}\n longitude = {}'.format(
            self.ID,
            self.in_plane,
            self.i_in_plane,
            '%.2f' % self.h,
            '%.2f' % self.r,
            '%.2f' % self.theta,
            '%.2f' % self.phi,
            '%.2f' % self.x,
            '%.2f' % self.y,
            '%.2f' % self.z,
            '%.2f' % math.degrees(self.inclination),
            '%.2f' % math.degrees(self.polar_angle),
            '%.2f' % math.degrees(self.latitude),
            '%.2f' % math.degrees(self.longitude))

    def createReceiveBlockProcess(self, block, propTime):
        """
        Function which starts a receiveBlock process upon receiving a block from a transmitter.
        """
        process = self.env.process(self.receiveBlock(block, propTime))
        
    # def record_load_process(self, env, total_time):
    #     self.load_per_second = []
    #     steps = int(total_time / 0.0001)
    #     for _ in range(steps):
    #         self.load_per_second.append(self.queue_length)
    #         yield env.timeout(0.0001)
            
    def monitor_sat_queue(self, env, interval=2):
        while True:
            print(f"t={env.now}, {self.ID} 队列长度={self.queue_length}")
            self.load_per_second.append(self.queue_length)
            yield env.timeout(interval)
                
    def receiveBlock(self, block, propTime):
        """rec
        Simpy process function:
        This function is used to handle the propagation delay of data blocks. This is done simply by waiting the time
        of the propagation delay and adding the block to the send-buffer afterwards. Since there are multiple buffers,
        this function looks at the next step in the blocks path and adds the block to the correct send-buffer.
        While the transmission delay is handled at the transmitter, the transmitter cannot also wait for the propagation
        delay, otherwise the send-buffer might be overfilled.
        Using this structure, if there are to be implemented limits on the sizes of the "receive-buffer" it could be
        handled by either limiting the amount of these processes that can occur at the same time, or limiting the size
        of the send-buffer.
        Adds the propagation time to the block attribute
        """
        # 1. 先计算当前队列长度
        current_queue_length = self.queue_length

        if block.path == -1:
            self.dropped_blocksbynoway += 1
            # print(f"卫星 {self.ID} 丢弃数据包 {block.ID}，路径为-1")
            return

        # 新增：判断队列长度
        if current_queue_length + 1 >= self.max_queue_length:
            self.dropped_blocksbyoverflow += 1
            # print(f"Satellite {self.ID} 丢弃数据包 {block.ID}，队列溢出")
            return

        # wait for block to fully propagate
        self.tempBlocks.append(block)
        yield self.env.timeout(propTime)
        # 超时判定
        if block.is_timeout_dropped:
            self.dropped_blocksbytime += 1
            # 从缓冲区彻底移除
            for i, tempBlock in enumerate(self.tempBlocks):
                if block.ID == tempBlock.ID:
                    self.tempBlocks.pop(i)
                    break
            return
        # ANCHOR KPI: propLatency receive block from sat
        block.propLatency += propTime
        for i, tempBlock in enumerate(self.tempBlocks):
            if block.ID == tempBlock.ID:
                self.tempBlocks.pop(i)
                break
        block.checkPoints.append(self.env.now)
        self.max_load = max(self.max_load, self.queue_length)
        if block.path == -1:
            print(f"Satellite {self.ID} 丢弃数据包 {block.ID}，路径为空")
            return  # 丢弃包

        # get this satellites index in the blocks path
        index = None
        for i, step in enumerate(block.path):
            if self.ID == step[0]:
                index = i
        if index == None:
            return

        # check if next step in path is GT (last step in path)
        if index == len(block.path) - 2:
            # add block to GT send-buffer
            if not self.sendBufferGT[0][0].triggered:
                self.sendBufferGT[0][0].succeed()
                self.sendBufferGT[1].append(block)
            else:
                newEvent = self.env.event().succeed()
                self.sendBufferGT[0].append(newEvent)
                self.sendBufferGT[1].append(block)

        else:
            ID = None
            isIntra = False
            # get ID of next sat
            for sat in self.intraSats:
                id = sat[1].ID
                if id == block.path[index + 1][0]:
                    ID = sat[1].ID
                    isIntra = True
            for sat in self.interSats:
                id = sat[1].ID
                if id == block.path[index + 1][0]:
                    ID = sat[1].ID

            if ID is not None:
                sendBuffer = None
                # find send-buffer for the satellite
                if isIntra:
                    for buffer in self.sendBufferSatsIntra:
                        if ID == buffer[2]:
                            sendBuffer = buffer
                else:
                    for buffer in self.sendBufferSatsInter:
                        if ID == buffer[2]:
                            sendBuffer = buffer

                # add block to buffer
                if not sendBuffer[0][0].triggered:
                    sendBuffer[0][0].succeed()
                    sendBuffer[1].append(block)
                else:
                    newEvent = self.env.event().succeed()
                    sendBuffer[0].append(newEvent)
                    sendBuffer[1].append(block)
            else:
                print(
                    "ERROR! Sat {} tried to send block to {} but did not have it in its linked satellite list".format(
                        self.ID, block.path[index + 1][0]))
                print(block.path)
                for neighbor in self.interSats:
                    print(neighbor[1].ID)
                for neighbor in self.intraSats:
                    print(neighbor[1].ID)
                print(block.isNewPath)
                print(block.oldPath)
                print(block.newPath)
                exit()

    def sendBlock(self, destination, isSat, isIntra=None):
        """
        Simpy process function:

        Sends data blocks that are filled and added to one of the send-buffers, a buffer which consists of a list of
        events and data blocks. Since there are multiple send-buffers, the function finds the correct buffer given
        information regarding the desired destination satellite or GT. The function monitors the send-buffer, and when
        the buffer contains one or more triggered events, the function will calculate the time it will take to send the
        block and trigger an event which notifies a separate process that a block has been sent.

        A process is running this method for each ISL and for the downLink GSL the satellite has. This will usually be
        4 ISL processes and 1 GSL process.
        """
        # 先更具进程确定sendBuffer 
        # ([<Event() object at 0x157168617f0>], [], '1_0')
        if isIntra is not None:
            sendBuffer = None
            if isSat:
                if isIntra:
                    for buffer in self.sendBufferSatsIntra:
                        if buffer[2] == destination[1].ID:
                            sendBuffer = buffer
                else: 
                    for buffer in self.sendBufferSatsInter:
                        if buffer[2] == destination[1].ID:
                            sendBuffer = buffer
                            
            # 使用改进的半双工逻辑
            while True:
                try:
                    # 检查是否有数据要发送
                    has_data = len(sendBuffer[1]) > 0 if sendBuffer else False
                    
                    # 使用改进的半双工检查，传入当前时间
                    if can_send_packet(self.ID, destination[1].ID, has_data, self.env.now):
                        yield sendBuffer[0][0]
                        # ANCHOR KPI: queueLatency at sat
                        sendBuffer[1][0].checkPointsSend.append(self.env.now)
                        timeToSend = sendBuffer[1][0].size / destination[2]
                        propTime = self.timeToSend(destination)
                        yield self.env.timeout(timeToSend)
                        receiver = destination[1]
                        if True in self.newBuffer and not isIntra and isSat:  # remake reference to buffer
                            if isIntra is not None:
                                sendBuffer = None
                                if isSat:
                                    if isIntra:
                                        for buffer in self.sendBufferSatsIntra:
                                            if buffer[2] == destination[1].ID:
                                                sendBuffer = buffer
                                    else:
                                        for buffer in self.sendBufferSatsInter:
                                            if buffer[2] == destination[1].ID:
                                                sendBuffer = buffer
                            else:
                                sendBuffer = self.sendBufferGT

                            for index, val in enumerate(self.newBuffer):
                                # each process will one by one remake their reference, and change one value to True.
                                # After all processes has done this, all values are back to False
                                if val:
                                    self.newBuffer[index] = False
                                    break
                        # ANCHOR KPI: txLatency ISL
                        if sendBuffer[1]:
                            # 安全访问
                            sendBuffer[1][0].txLatency += timeToSend
                            receiver.createReceiveBlockProcess(sendBuffer[1][0], propTime)
                        else:
                            # 缓冲区已空，跳过或安全退出
                            continue
                        # remove from own buffer
                        if len(sendBuffer[0]) == 1:
                            sendBuffer[0].pop(0)
                            sendBuffer[1].pop(0)
                            sendBuffer[0].append(self.env.event())
                        else:
                            sendBuffer[0].pop(0)
                            sendBuffer[1].pop(0)
                        # 这里加上max_load更新
                        self.max_load = max(self.max_load, self.queue_length)
                        
                        # 通知已发送一个包
                        packet_sent(self.ID, destination[1].ID)
                        
                        # 如果没有更多数据，主动释放链路
                        if len(sendBuffer[1]) == 0:
                            release_link(self.ID, destination[1].ID)
                    else:
                        # 不能发送，极短等待以减少性能损失
                        yield self.env.timeout(WAIT_TIME)  # 等待1ms再重试，大幅提高性能
                except simpy.Interrupt:
                    # 进程被中断，释放链路并优雅退出（与原版本保持一致）
                    release_link(self.ID, destination[1].ID)
                    break
                        
                        
        else:
            sendBuffer = self.sendBufferGT
        #([<Event() object at 0x14f01f3b920>], [])
     
            while True:
                try:
                    yield sendBuffer[0][0]
                    # ANCHOR KPI: queueLatency at sat
                    sendBuffer[1][0].checkPointsSend.append(self.env.now)

                
                    propTime = self.timeToSend(self.linkedGT.linkedSat)
                    timeToSend = sendBuffer[1][0].size / self.downRate
                    yield self.env.timeout(timeToSend)
                    receiver = self.linkedGT

        
                    if True in self.newBuffer and not isIntra and isSat:  # remake reference to buffer
                        if isIntra is not None:
                            sendBuffer = None
                            if isSat:
                                if isIntra:
                                    for buffer in self.sendBufferSatsIntra:
                                        if buffer[2] == destination[1].ID:
                                            sendBuffer = buffer
                                else:
                                    for buffer in self.sendBufferSatsInter:
                                        if buffer[2] == destination[1].ID:
                                            sendBuffer = buffer
                        else:
                            sendBuffer = self.sendBufferGT

                        for index, val in enumerate(self.newBuffer):
                            # each process will one by one remake their reference, and change one value to True.
                            # After all processes has done this, all values are back to False
                            if val:
                                self.newBuffer[index] = False
                                break

                    # ANCHOR KPI: txLatency ISL
                    if sendBuffer[1]:
                        # 安全访问
                        sendBuffer[1][0].txLatency += timeToSend
                        receiver.createReceiveBlockProcess(sendBuffer[1][0], propTime)
                    else:
                        # 缓冲区已空，跳过或安全退出
                        continue

                    # remove from own buffer
                    if len(sendBuffer[0]) == 1:
                        sendBuffer[0].pop(0)
                        sendBuffer[1].pop(0)
                        sendBuffer[0].append(self.env.event())

                    else:
                        sendBuffer[0].pop(0)
                        sendBuffer[1].pop(0)
                    # 这里加上max_load更新
                    self.max_load = max(self.max_load, self.queue_length)
                except simpy.Interrupt:
                    break

    def adjustDownRate(self):
        """
        Adjusts the downlink data rate based on the distance to the linked GT.
        """
        speff_thresholds = np.array(
            [0, 0.434841, 0.490243, 0.567805, 0.656448, 0.789412, 0.889135, 0.988858, 1.088581, 1.188304, 1.322253,
             1.487473, 1.587196, 1.647211, 1.713601, 1.779991, 1.972253, 2.10485, 2.193247, 2.370043, 2.458441,
             2.524739, 2.635236, 2.637201, 2.745734, 2.856231, 2.966728, 3.077225, 3.165623, 3.289502, 3.300184,
             3.510192, 3.620536, 3.703295, 3.841226, 3.951571, 4.206428, 4.338659, 4.603122, 4.735354, 4.933701,
             5.06569, 5.241514, 5.417338, 5.593162, 5.768987, 5.900855])
        lin_thresholds = np.array(
            [1e-10, 0.5188000389, 0.5821032178, 0.6266138647, 0.751622894, 0.9332543008, 1.051961874, 1.258925412,
             1.396368361, 1.671090614, 2.041737945, 2.529297996, 2.937649652, 2.971666032, 3.25836701, 3.548133892,
             3.953666201, 4.518559444, 4.83058802, 5.508076964, 6.45654229, 6.886522963, 6.966265141, 7.888601176,
             8.452788452, 9.354056741, 10.49542429, 11.61448614, 12.67651866, 12.88249552, 14.48771854, 14.96235656,
             16.48162392, 18.74994508, 20.18366364, 23.1206479, 25.00345362, 30.26913428, 35.2370871, 38.63669771,
             45.18559444, 49.88844875, 52.96634439, 64.5654229, 72.27698036, 76.55966069, 90.57326009])
        db_thresholds = np.array(
            [-100.00000, -2.85000, -2.35000, -2.03000, -1.24000, -0.30000, 0.22000, 1.00000, 1.45000, 2.23000, 3.10000,
             4.03000, 4.68000, 4.73000, 5.13000, 5.50000, 5.97000, 6.55000, 6.84000, 7.41000, 8.10000, 8.38000, 8.43000,
             8.97000, 9.27000, 9.71000, 10.21000, 10.65000, 11.03000, 11.10000, 11.61000, 11.75000, 12.17000, 12.73000,
             13.05000, 13.64000, 13.98000, 14.81000, 15.47000, 15.87000, 16.55000, 16.98000, 17.24000, 18.10000,
             18.59000, 18.84000, 19.57000])

        pathLoss = 10 * np.log10((4 * math.pi * self.linkedGT.linkedSat[0] * self.ngeo2gt.f / Vc) ** 2)
        snr = 10 ** ((self.ngeo2gt.maxPtx_db + self.ngeo2gt.G - pathLoss - self.ngeo2gt.No) / 10)
        shannonRate = self.ngeo2gt.B * np.log2(1 + snr)

        feasible_speffs = speff_thresholds[np.nonzero(lin_thresholds <= snr)]
        speff = self.ngeo2gt.B * feasible_speffs[-1]
        self.downRate = speff * liuliang_beishu_down
        # print(f"卫星 {self.ID}链接的网关{self.linkedGT.ID}的下行速率: {self.downRate} bit/s")

    def timeToSend(self, linkedSat):
        """
        Calculates the propagation time of a block going from satellite to satellite.
        """
        distance = linkedSat[0]
        pTime = distance / Vc
        return pTime

    def findNeighbours(self, earth):
        self.linked = None  # Closest sat linked
        self.upper = earth.LEO[self.in_plane].sats[self.i_in_plane - 1]  # Previous sat in the same plane
        if self.i_in_plane < self.n_sat - 1:
            self.lower = earth.LEO[self.in_plane].sats[self.i_in_plane + 1]  # Following sat in the same plane
        else:
            self.lower = earth.LEO[self.in_plane].sats[0]  # last satellite of the plane

    def rotate(self, delta_t, longitude, period):
        """
        Rotates the satellite by re-calculating the sperical coordinates, Cartesian coordinates, and longitude and
        latitude adjusted for the new longitude of the orbit, and fraction the elapsed time makes up of the orbit time
        of the satellite.
        """
        # Updating spherical coordinates upon rotation (these are phi, theta before inclination)
        self.phi = longitude
        self.theta = self.theta + 2 * math.pi * delta_t / period
        self.theta = self.theta % (2 * math.pi)

        # Calculating x,y,z coordinates with inclination
        self.x = self.r * (
                    math.sin(self.theta) * math.cos(self.phi) - math.cos(self.theta) * math.sin(self.phi) * math.sin(
                self.inclination))
        self.y = self.r * (
                    math.sin(self.theta) * math.sin(self.phi) + math.cos(self.theta) * math.cos(self.phi) * math.sin(
                self.inclination))
        self.z = self.r * math.cos(self.theta) * math.cos(self.inclination)
        self.polar_angle = self.theta  # Angle within orbital plane [radians]
        # updating latitude and longitude after rotation [degrees]
        self.latitude = math.asin(self.z / self.r)  # latitude corresponding to the satellite
        # longitude corresponding to satellite
        if self.x > 0:
            self.longitude = math.atan(self.y / self.x)
        elif self.x < 0 and self.y >= 0:
            self.longitude = math.pi + math.atan(self.y / self.x)
        elif self.x < 0 and self.y < 0:
            self.longitude = math.atan(self.y / self.x) - math.pi
        elif self.y > 0:
            self.longitude = math.pi / 2
        elif self.y < 0:
            self.longitude = -math.pi / 2
        else:
            self.longitude = 0

    def getLinkLatencies(self, graph):
        latencies = []
        for sat in self.intraSats:
            latencies.append(sat[0] / Vc)
        for sat in self.interSats:
            latencies.append(sat[0] / Vc)
        return latencies

    def distance_GSL(self, satellite):
        """
        计算当前卫星与另一个卫星之间的距离
        """
        satCoords = [satellite.x, satellite.y, satellite.z]
        thisCoords = [self.x, self.y, self.z]

        distance = math.dist(satCoords, thisCoords)
        return distance




class edge:
    def __init__(self, sati, satj, slant_range, dji, dij, shannonRate):
        self.i = sati  # sati ID
        self.j = satj  # satj ID
        self.slant_range = slant_range  # distance between both sats
        self.dji = dji  # direction from sati to satj
        self.dij = dij  # direction from sati to satj
        self.shannonRate = shannonRate  # max dataRate between sat1 and satj

    def __repr__(self):
        return '\n node i: {}, node j: {}, slant_range: {}, shannonRate: {}'.format(
            self.i,
            self.j,
            self.slant_range,
            self.shannonRate)

    def __cmp__(self, other):
        if hasattr(other, 'slant_range'):  # returns true if has 'weight' attribute
            return self.slant_range.__cmp__(other.slant_range)


class DataBlock:
    """
    Class for outgoing block of data from the gateways.
    Instead of simulating the individual data packets from each user, data is gathered at the GTs in blocks - one for
    each destination GT. Once a block is filled with data it is sent as one unit to the destination GT.
    """

    def __init__(self, source, destination, ID, creationTime, env):
        self.env = env
        self.size = 64800 * beishu  # size in bits
        self.destination = destination
        self.source = source
        self.ID = ID  # a string which holds the source id, destination id, and index of the block, e.g. "1_2_12"
        self.timeAtFull = None  # the simulation time at which the block was full and was ready to be sent.
        self.creationTime = creationTime  # the simulation time at which the block was created.
        self.timeAtFirstTransmission = None  # the simulation time at which the block left the GT.
        self.checkPoints = []  # list of simulation reception times at node with the first entry being the reception time at first sat - can be expanded to include the sat IDs at each checkpoint
        self.checkPointsSend = []  # list of times after the block was sent at each node
        self.path = []
        self.queueLatency = (None, None)  # total time acumulated in the queues
        self.txLatency = 0  # total transmission time
        self.propLatency = 0  # total propagation latency
        self.totLatency = 0  # total latency
        self.isNewPath = False
        self.oldPath = []
        self.newPath = []
        self.is_timeout_dropped = False
        self.is_finished = False
        self.env.process(self.block_timeout_monitor(self.env))

    # 2. 超时监控进程
    def block_timeout_monitor(self, env):
        '''
        实时监控数据包存在时间，超时后设置标志
        '''
        yield env.timeout(MAX_BLOCK_TRANSMIT_TIME)
        if not self.is_finished:
            self.is_timeout_dropped = True
            # print(f"数据包{self.ID}超时丢弃")

    def getQueueTime(self):
        '''
        The queue latency is computed in two steps:
        First one: time when the block is sent for the first time - time when the the block is created
        Rest of the steps: sum(checkpoint (Arrival time at node) - checkpointsSend (send time at previous node))
        '''
        queueLatency = [0, []]
        if self.timeAtFirstTransmission is not None:
            queueLatency[0] += self.timeAtFirstTransmission - self.creationTime  # ANCHOR first step
            queueLatency[1].append(self.timeAtFirstTransmission - self.creationTime)
        else:
            self.queueLatency = queueLatency
            return queueLatency
        for arrived, sendReady in zip(self.checkPoints, self.checkPointsSend):  # rest of the steps
            queueLatency[0] += sendReady - arrived
            queueLatency[1].append(sendReady - arrived)

        self.queueLatency = queueLatency
        return queueLatency

    def getTotalTransmissionTime(self):
        totalTime = 0
        if len(self.checkPoints) == 1:
            return self.checkPoints[0] - self.timeAtFirstTransmission

        lastTime = self.creationTime
        for time in self.checkPoints:
            totalTime += time - lastTime
            lastTime = time
        # ANCHOR KPI: totLatency
        self.totLatency = totalTime
        return totalTime

    def __repr__(self):
        return 'ID = {}\n Source:\n {}\n Destination:\n {}\nTotal latency: {}'.format(
            self.ID,
            self.source,
            self.destination,
            self.totLatency
        )


class Gateway:
    """
    Class for the gateways (or concentrators). Each gateway will exist as an instance of this class
    which means that each ground station will have separate processes filling and sending blocks to all other GTs.
    """

    def __init__(self, name: str, ID: int, latitude: float, longitude: float, totalX: int, totalY: int, totalGTs, env,
                 totalLocations, earth, pathMetric):
        self.earth = earth

        self.name = name
        self.ID = ID
        self.latitude = latitude  # number is already in degrees
        self.longitude = longitude  # number is already in degrees

        # using the formulas from the set_window() function in the Earth class to the location in terms of cell grid.
        self.gridLocationX = int((0.5 + longitude / 360) * totalX)
        self.gridLocationY = int((0.5 - latitude / 180) * totalY)
        self.cellsInRange = []  # format: [ [(lat,long), userCount, distance], [..], .. ]
        self.totalGTs = totalGTs  # number of GTs including itself
        self.totalLocations = totalLocations  # number of possible GTs
        self.totalAvgFlow = None  # total combined average flow from all users in bits per second
        self.totalX = totalX
        self.totalY = totalY

        # cartesian coordinates
        self.polar_angle = (math.pi / 2 - math.radians(self.latitude) + 2 * math.pi) % (
                    2 * math.pi)  # Polar angle in radians
        self.x = Re * math.cos(math.radians(self.longitude)) * math.sin(self.polar_angle)
        self.y = Re * math.sin(math.radians(self.longitude)) * math.sin(self.polar_angle)
        self.z = Re * math.cos(self.polar_angle)

        # satellite linking structure
        self.satsOrdered = []
        self.satIndex = 0
        self.linkedSat = (None, None)  # (distance, sat)
        self.graph = nx.Graph()

        # simpy attributes
        self.env = env  # simulation environment
        self.datBlocks = []  # list of outgoing data blocks - one for each destination GT
        self.fillBlocks = []  # list of simpy processes which fills up the data blocks
        self.sendBlocks = env.process(self.sendBlock())  # simpy process which sends the data blocks
        self.sendBuffer = ([env.event()], [])  # queue of blocks that are ready to be sent
        self.paths = {}  # dictionary for destination: path pairs
        self.pathMetric = pathMetric

        self.receiveFraction = 0

        # comm attributes
        self.dataRate = None
        self.gs2ngeo = RFlink(
            frequency=30e9,
            bandwidth=500e6,
            maxPtx=20,
            aDiameterTx=0.33,
            aDiameterRx=0.26,
            pointingLoss=0.3,
            noiseFigure=2,
            noiseTemperature=290,
            min_rate=10e3
        )

    def makeFillBlockProcesses(self, Receivers, method, fractionIndex):
        """
        Creates the processes for filling the data blocks and adding them to the send-buffer. A separate process for
        each destination gateway is created.
        """

        self.totalGTs = len(Receivers)
        for receiverIndex, Receiver in enumerate(Receivers):
            if Receiver != self:
                # add a process for each destination which runs the function 'fillBlock'
                self.fillBlocks.append(
                    self.env.process(self.fillBlock(Receiver, method, [fractionIndex, receiverIndex])))

    def fillBlock(self, destination, method, fractionIndex):
        """
        Simpy process function:

        Creates a block headed for a given destination, finds the time for a block to be full and adds the block to the
        send-buffer after the calculated time.

        A separate process for each destination gateway will be running this function.
        """
        index = 0
        unavailableDestinationBuffer = []

        while generating_new_blocks:
            try:
                # create a new block to be filled
                block = DataBlock(self, destination, str(self.ID) + "_" + str(destination.ID) + "_" + str(index),
                                  self.env.now, self.env)

                timeToFull, _ = self.timeToFullBlock(block, method, fractionIndex)

                yield self.env.timeout(timeToFull)  # wait until block is full

                if block.destination.linkedSat[0] is None:
                    unavailableDestinationBuffer.append(block)
                else:
                    while unavailableDestinationBuffer:  # empty buffer before adding new block
                        if not self.sendBuffer[0][0].triggered:
                            self.sendBuffer[0][0].succeed()
                            self.sendBuffer[1].append(unavailableDestinationBuffer[0])
                            unavailableDestinationBuffer.pop(0)
                        else:
                            newEvent = self.env.event().succeed()
                            self.sendBuffer[0].append(newEvent)
                            self.sendBuffer[1].append(unavailableDestinationBuffer[0])
                            unavailableDestinationBuffer.pop(0)

                    block.path = self.paths[destination.name]
                    if not block.path:
                        print(self.name, destination.name)
                        exit()
                    block.timeAtFull = self.env.now
                    createdBlocks.append(block)
                    # add block to send-buffer
                    if not self.sendBuffer[0][0].triggered:
                        self.sendBuffer[0][0].succeed()
                        self.sendBuffer[1].append(block)
                    else:
                        newEvent = self.env.event().succeed()
                        self.sendBuffer[0].append(newEvent)
                        self.sendBuffer[1].append(block)
                    index += 1
            except simpy.Interrupt:
                break

    def sendBlock(self):
        """
        Simpy process function:

        Sends data blocks that are filled and added to the send-buffer which is a list of events and data blocks. The
        function monitors the send-buffer, and when the buffer contains one or more triggered events, the function will
        calculate the time it will take to send the block (yet to be implemented), and trigger an event which notifies
        a separate process that a block has been sent (yet to be implemented).

        After a block is sent, the function will send the next, if any more blocks are ready to be sent.

        (While it is assumed that if a buffer is full and ready to be sent it will always be at the first index,
        the method simpy.AnyOf is used. The end result is the same and this method is simple to implement.
        Furthermore, it allows for handling of such errors where a later index is ready but the first is not.
        this case is, however, not handled.)

        Since there is only one link on the GT for sending, there will only be one process running this method.
        """
        blockSize = 64800 * beishu
        while True:
            yield self.sendBuffer[0][0]  # event 0 of block 0

            # wait until a satellite is linked
            while self.linkedSat[0] is None:
                yield self.env.timeout(0.1)

            # calculate propagation time and transmission time
            propTime = self.timeToSend(self.linkedSat)
            timeToSend = blockSize / self.dataRate

            self.sendBuffer[1][0].timeAtFirstTransmission = self.env.now
            yield self.env.timeout(timeToSend)
            # ANCHOR KPI: txLatency send block from GT
            self.sendBuffer[1][0].txLatency += timeToSend

            if not self.sendBuffer[1][0].path:
                print(self.sendBuffer[1][0].source.name, self.sendBuffer[1][0].destination.name)
                exit()

            # if the path metric is "latency", then the graph should be updated to account for current queue sizes
            # at all satellites.
            if self.pathMetric == "latency":
                self.updateGraph(self.sendBuffer[1][0])

            self.linkedSat[1].createReceiveBlockProcess(self.sendBuffer[1][0], propTime)

            # remove from own sendBuffer
            if len(self.sendBuffer[0]) == 1:
                self.sendBuffer[0].pop(0)
                self.sendBuffer[1].pop(0)
                self.sendBuffer[0].append(self.env.event())
            else:
                self.sendBuffer[0].pop(0)
                self.sendBuffer[1].pop(0)

    def timeToSend(self, linkedSat):
        distance = linkedSat[0]
        pTime = distance / Vc
        return pTime

    def createReceiveBlockProcess(self, block, propTime):
        """
        Function which starts a receiveBlock process upon receiving a block from a transmitter.
        Adds the propagation time to the block attribute
        """

        process = self.env.process(self.receiveBlock(block, propTime))

    def receiveBlock(self, block, propTime):
        """
        Simpy process function:

        This function is used to handle the propagation delay of data blocks. This is done simply by waiting the time
        of the propagation delay. As a GT will always be the last step in a block's path, there is no need to send the
        block further. After the propagation delay, the block is simply added to a list of finished blocks so the KPIs
        can be tracked at the end of the simulation.

        While the transmission delay is handled at the transmitter, the transmitter cannot also wait for the propagation
        delay, otherwise the send-buffer might be overfilled.
        """
        # wait for block to fully propagate
        yield self.env.timeout(propTime)
        # ANCHOR KPI: propLatency send block from GT
        block.propLatency += propTime

        block.checkPoints.append(self.env.now)
        block.is_finished = True
        receivedDataBlocks.append(block)
        
        # 统计每秒成功传输的数据包数量
        current_second = int(self.env.now)
        global packets_per_second
        if current_second in packets_per_second:
            packets_per_second[current_second] += 1
        else:
            packets_per_second[current_second] = 1

    def cellDistance(self, cell) -> float:
        """
        Calculates the distance to the specified cell (assumed the center of the cell).
        Calculation is based on the geopy package which uses the 'WGS-84' model for earth shape.
        """
        cellCoord = (math.degrees(cell.latitude),
                     math.degrees(cell.longitude))  # cell lat and long is saved in a format which is not degrees
        gTCoord = (self.latitude, self.longitude)

        return geopy.distance.geodesic(cellCoord, gTCoord).km

    def distance_GSL(self, satellite):
        """
        Distance between GT and satellite is calculated using the distance formula based on the cartesian coordinates
        in 3D space.
        """

        satCoords = [satellite.x, satellite.y, satellite.z]
        GTCoords = [self.x, self.y, self.z]

        distance = math.dist(satCoords, GTCoords)
        return distance

    def adjustDataRate(self):

        speff_thresholds = np.array(
            [0, 0.434841, 0.490243, 0.567805, 0.656448, 0.789412, 0.889135, 0.988858, 1.088581, 1.188304, 1.322253,
             1.487473, 1.587196, 1.647211, 1.713601, 1.779991, 1.972253, 2.10485, 2.193247, 2.370043, 2.458441,
             2.524739, 2.635236, 2.637201, 2.745734, 2.856231, 2.966728, 3.077225, 3.165623, 3.289502, 3.300184,
             3.510192, 3.620536, 3.703295, 3.841226, 3.951571, 4.206428, 4.338659, 4.603122, 4.735354, 4.933701,
             5.06569, 5.241514, 5.417338, 5.593162, 5.768987, 5.900855])
        lin_thresholds = np.array(
            [1e-10, 0.5188000389, 0.5821032178, 0.6266138647, 0.751622894, 0.9332543008, 1.051961874, 1.258925412,
             1.396368361, 1.671090614, 2.041737945, 2.529297996, 2.937649652, 2.971666032, 3.25836701, 3.548133892,
             3.953666201, 4.518559444, 4.83058802, 5.508076964, 6.45654229, 6.886522963, 6.966265141, 7.888601176,
             8.452788452, 9.354056741, 10.49542429, 11.61448614, 12.67651866, 12.88249552, 14.48771854, 14.96235656,
             16.48162392, 18.74994508, 20.18366364, 23.1206479, 25.00345362, 30.26913428, 35.2370871, 38.63669771,
             45.18559444, 49.88844875, 52.96634439, 64.5654229, 72.27698036, 76.55966069, 90.57326009])
        db_thresholds = np.array(
            [-100.00000, -2.85000, -2.35000, -2.03000, -1.24000, -0.30000, 0.22000, 1.00000, 1.45000, 2.23000, 3.10000,
             4.03000, 4.68000, 4.73000, 5.13000, 5.50000, 5.97000, 6.55000, 6.84000, 7.41000, 8.10000, 8.38000, 8.43000,
             8.97000, 9.27000, 9.71000, 10.21000, 10.65000, 11.03000, 11.10000, 11.61000, 11.75000, 12.17000, 12.73000,
             13.05000, 13.64000, 13.98000, 14.81000, 15.47000, 15.87000, 16.55000, 16.98000, 17.24000, 18.10000,
             18.59000, 18.84000, 19.57000])

        pathLoss = 10 * np.log10((4 * math.pi * self.linkedSat[0] * self.gs2ngeo.f / Vc) ** 2)
        snr = 10 ** ((self.gs2ngeo.maxPtx_db + self.gs2ngeo.G - pathLoss - self.gs2ngeo.No) / 10)
        shannonRate = self.gs2ngeo.B * np.log2(1 + snr)

        feasible_speffs = speff_thresholds[np.nonzero(lin_thresholds <= snr)]
        speff = self.gs2ngeo.B * feasible_speffs[-1]

        self.dataRate = speff * liuliang_beishu_UP
        # print(f"网关 {self.ID}的上行到卫星{self.linkedSat[1].ID}的速率: {self.dataRate} bit/s")

    def orderSatsByDist(self, constellation):
        """
        Calculates the distance from the GT to all satellites and saves a sorted (least to greatest distance) list of
        all the satellites that are within range of the GT.
        """
        sats = []
        index = 0
        for orbitalPlane in constellation:
            for sat in orbitalPlane.sats:
                d_GSL = self.distance_GSL(sat)
                # ensure that the satellite is within range
                if d_GSL <= sat.maxSlantRange():
                    sats.append((d_GSL, sat, [index]))
                index += 1
        sats.sort()
        self.satsOrdered = sats

    def addRefOnSat(self):
        """
        Adds a reference of the GT on a satellite based on the local list of satellites that are within range of the GT.
        This function is used in the greedy version of the 'linkSats2GTs()' method in the Earth class.
        The function uses a local indexing number to choose which satellite to add a reference to. If the satellite
        already has a reference, the GT checks if it is closer than the existing reference. If it is closer, it
        overwrites the reference and forces the other GT to add a reference to the next satellite it its own list.
        """
        if self.satIndex >= len(self.satsOrdered):
            self.linkedSat = (None, None)
            print("No satellite for GT {}".format(self.name))
            return

        # check if satellite has reference
        if self.satsOrdered[self.satIndex][1].linkedGT is None:
            # add self as reference on satellite
            self.satsOrdered[self.satIndex][1].linkedGT = self
            self.satsOrdered[self.satIndex][1].GTDist = self.satsOrdered[self.satIndex][0]

        # check if satellites reference is further away than this GT
        elif self.satsOrdered[self.satIndex][1].GTDist < self.satsOrdered[self.satIndex][0]:
            # force other GT to increment satIndex and check next satellite in its local ordered list
            self.satsOrdered[self.satIndex][1].linkedGT.satIndex += 1
            self.satsOrdered[self.satIndex][1].linkedGT.addRefOnSat()

            # add self as reference on satellite
            self.satsOrdered[self.satIndex][1].linkedGT = self
            self.satsOrdered[self.satIndex][1].GTDist = self.satsOrdered[self.satIndex][0]
        else:
            self.satIndex += 1
            if self.satIndex == len(self.satsOrdered):
                self.linkedSat = (None, None)
                print("No satellite for GT {}".format(self.name))
                return

            self.addRefOnSat()

    def link2Sat(self, dist, sat):
        """
        Links the GT to the satellite chosen in the 'linkSats2GTs()' method in the Earth class and makes sure that the
        data rate for the RFlink to the satellite is updated.
        """
        self.linkedSat = (dist, sat)
        sat.linkedGT = self
        sat.GTDist = dist
        self.adjustDataRate()

    def addCell(self, cellInfo):
        """
        Links a cell to the GT by adding the relevant information of the cell to the local list "cellsInRange".
        """
        self.cellsInRange.append(cellInfo)

    def removeCell(self, cell):
        """
        Unused function
        """
        for i, cellInfo in enumerate(self.cellsInRange):
            if cell.latitude == cellInfo[0][0] and cell.longitude == cellInfo[0][1]:
                cellInfo.pop(i)
                return True
        return False

    def findCellsWithinRange(self, earth, maxDistance):
        """
        This function finds the cells that are within the coverage area of the gateway instance. The cells are
        found by checking cells one at a time from the location of the gateway moving outward in a circle until
        the edge of the circle around the terminal exclusively consists of cells that border cells which are outside the
        coverage area. This is an optimized way of finding the cells within the coverage area, as only a limited number
        of cells outside the coverage is checked.

        The size of the area that is checked for is based on the parameter 'maxDistance' which can be seen as the radius
        of the coverage area in kilometers.

        The function will not "link" the cells and the gateway. Instead, it will only add a reference in the
        cells to the closest GT. As a result, all GTs must run this function before any linking is performed. The
        linking is done in the function: "linkCells2GTs()", in the Earth class, which also runs this function. This is
        done to handle cases where the coverage areas of two or more GTs are overlapping and the cells must only link to
        one of the GTs.

        The information added to the "cellsWithinRange" list is used for generating flows from the cells to each GT.
        """

        # Up right:
        isWithinRangeX = True
        x = self.gridLocationX
        while isWithinRangeX:
            y = self.gridLocationY
            isWithinRangeY = True
            if x == earth.total_x:  # "roll over" to opposite side of grid.
                x = 0
            cell = earth.cells[x][y]
            distance = self.cellDistance(cell)
            if distance > maxDistance:
                isWithinRangeY = False
                isWithinRangeX = False
            while isWithinRangeY:
                if y == -1:  # "roll over" to opposite side of grid.
                    y = earth.total_y - 1
                cell = earth.cells[x][y]
                distance = self.cellDistance(cell)
                if distance > maxDistance:
                    isWithinRangeY = False
                else:
                    # check if any GT has been added to cell, and if any has check if current GT is closer.
                    if cell.gateway is None or cell.gateway is not None and distance < cell.gateway[1]:
                        # No GT is added to cell or current GT is closer - add current GT.
                        cell.gateway = (self, distance)
                y -= 1  # the y-axis is flipped in the cell grid.
            x += 1

        # Down right:
        isWithinRangeX = True
        x = self.gridLocationX
        while isWithinRangeX:
            y = self.gridLocationY + 1
            isWithinRangeY = True
            if x == earth.total_x:  # "roll over" to opposite side of grid.
                x = 0
            cell = earth.cells[x][y]
            distance = self.cellDistance(cell)
            if distance > maxDistance:
                isWithinRangeY = False
                isWithinRangeX = False
            while isWithinRangeY:
                if y == earth.total_y:  # "roll over" to opposite side of grid.
                    y = 0
                cell = earth.cells[x][y]
                distance = self.cellDistance(cell)
                if distance > maxDistance:
                    isWithinRangeY = False
                else:
                    # check if any GT has been added to cell, and if any has check if current GT is closer.
                    if cell.gateway is None or cell.gateway is not None and distance < cell.gateway[1]:
                        # No GT is added to cell or current GT is closer - add current GT.
                        cell.gateway = (self, distance)
                y += 1  # the y-axis is flipped in the cell grid.
            x += 1

        # up left:
        isWithinRangeX = True
        x = self.gridLocationX - 1
        while isWithinRangeX:
            y = self.gridLocationY
            isWithinRangeY = True
            if x == -1:  # "roll over" to opposite side of grid.
                x = earth.total_x - 1
            cell = earth.cells[x][y]
            distance = self.cellDistance(cell)
            if distance > maxDistance:
                isWithinRangeY = False
                isWithinRangeX = False
            while isWithinRangeY:
                if y == -1:  # "roll over" to opposite side of grid.
                    y = earth.total_y - 1
                cell = earth.cells[x][y]
                distance = self.cellDistance(cell)
                if distance > maxDistance:
                    isWithinRangeY = False
                else:
                    # check if any GT has been added to cell, and if any has check if current GT is closer.
                    if cell.gateway is None or cell.gateway is not None and distance < cell.gateway[1]:
                        # No GT is added to cell or current GT is closer - add current GT.
                        cell.gateway = (self, distance)
                y -= 1  # the y-axis is flipped in the cell grid.
            x -= 1

        # down left:
        isWithinRangeX = True
        x = self.gridLocationX - 1
        while isWithinRangeX:
            y = self.gridLocationY + 1
            isWithinRangeY = True
            if x == -1:  # "roll over" to opposite side of grid.
                x = earth.total_x - 1
            cell = earth.cells[x][y]
            distance = self.cellDistance(cell)
            if distance > maxDistance:
                isWithinRangeY = False
                isWithinRangeX = False
            while isWithinRangeY:
                if y == -1:  # "roll over" to opposite side of grid.
                    y = earth.total_y - 1
                cell = earth.cells[x][y]
                distance = self.cellDistance(cell)
                if distance > maxDistance:
                    isWithinRangeY = False
                else:
                    # check if any GT has been added to cell, and if any has check if current GT is closer.
                    if cell.gateway is None or cell.gateway is not None and distance < cell.gateway[1]:
                        # No GT is added to cell or current GT is closer - add current GT.
                        cell.gateway = (self, distance)
                y += 1  # the y-axis is flipped in the cell grid.
            x -= 1

    def timeToFullBlock(self, block, method, fractionIndex):
        """
        Calculates the average time it will take to fill up a data block and returns the actual time based on a
        random variable following an exponential distribution.
        The method parameter determines how the fractions of the data generation to each destination gateway are handled
        """

        # 检查totalAvgFlow是否为None或0，如果是则设置默认值
        if self.totalAvgFlow is None or self.totalAvgFlow == 0:
            print(f"警告: 网关 {self.name} 的totalAvgFlow为{self.totalAvgFlow}，设置为默认值")
            self.totalAvgFlow = 1000  # 设置一个默认值

        if method == "fraction":
            flow = self.totalAvgFlow * self.earth.fractions[fractionIndex[0], fractionIndex[1]]  # dynamic fractions

        # the next two methods splits the traffic evenly among the active gateways
        elif method == "CurrentNumb":
            # Utilises all the generated traffic regardless of the number of active gateways
            flow = self.totalAvgFlow / (self.totalGTs - 1)

        elif method == "totalNumb":
            # Keeps the fraction to each gateway the same regardless of number of active gateways
            flow = self.totalAvgFlow / (len(self.totalLocations) - 1)

        else:
            print("incorrect method called")
            exit()
        # print(f"网关 {self.name}传输到其他单独网关的flow: {flow} bit/s")
        avgTime = block.size / flow  # the average time to fill the buffer in seconds
        # print(f"网关 {self.name}填满一个数据包的平均时间avgTime: {avgTime} s")
        time = np.random.exponential(scale=avgTime)  # the actual time to fill the buffer after adjustment by exp dist.

        return time, flow

    def getTotalFlow(self, avgFlowPerUser, distanceFunc, maxDistance, capacity=None, fraction=1.0):
        """
        This function is used as a precursor for the 'timeToFillBlock' method. Based on one of two distance functions
        this function finds the combined average flow from the combined users within the ground coverage area of the GT.

        Calculates the average combined flow from all cells scaling with distance in one of two ways:
            For the step function this means that it essentially just counts the number of users from the local list and
            multiplies with the flowPerUser value.

            For the slope it means that the slope is found using the flowPerUser and maxDistance as the gradient where
            the function gives 0 at the maximum distance.

            If this logic should be changed, it is important that it is done so in accordance with the
            "findCellsWithinRange" method.
        """

        totalAvgFlow = 0
        avgFlowPerUser = 8593 * 8 * liuliang_beishu  # average traffic usage per second in bits
        print(f"用户的avgFlowPerUser: {avgFlowPerUser} bit/s")
        if distanceFunc == "Step":
            for cell in self.cellsInRange:
                totalAvgFlow += cell[1] * avgFlowPerUser

        elif distanceFunc == "Slope":
            gradient = (0 - avgFlowPerUser) / (maxDistance - 0)
            for cell in self.cellsInRange:
                totalAvgFlow += (gradient * cell[2] + avgFlowPerUser) * cell[1]

        else:
            print("Error, distance function not recognized. Provided function = {}. Allowed functions: {} or {}".format(
                distanceFunc,
                "Step",
                "slope"))
            exit()

        if self.linkedSat[0] is None:
            self.dataRate = self.gs2ngeo.min_rate

        if not capacity:
            capacity = self.dataRate

            # 确保在没有数据时设置一个默认值
        if totalAvgFlow == 0:
            self.totalAvgFlow = 1  # 设置一个默认的最小值
            print(f"警告: 网关 {self.name} 没有计算出流量，设置默认最小值")

       
        elif totalAvgFlow < capacity * fraction :
            self.totalAvgFlow = totalAvgFlow
        else:
            self.totalAvgFlow = capacity * fraction * (liuliang_beishu/30)

    def updateGraph(self, block):
        """
        This function is used when a block is about to be transmitted if the path metric is set to "latency".
        The function updates the weights of the constellation graph to take into account the current queue sizes at all
        satellites. It also finds the new shortest path for the block based on the new weights.
        """
        for plane in self.earth.LEO:
            for satellite in plane.sats:
                latencies = satellite.getLinkLatencies(self.graph)
                for latency in latencies:
                    nx.set_edge_attributes(self.graph, {(satellite.ID, latency[0]): {'latency': latency[1]}})
        block.path = getShortestPath(self.name, block.destination.name, "latency", self.graph)

    def __eq__(self, other):
        if self.latitude == other.latitude and self.longitude == other.longitude:
            return True
        else:
            return False

    def __repr__(self):
        return 'Location = {}\n Longitude = {}\n Latitude = {}\n pos x= {}, pos y= {}, pos z= {}'.format(
            self.name,
            self.longitude,
            self.latitude,
            self.x,
            self.y,
            self.z)


# A single cell on earth
class Cell:
    def __init__(self, total_x, total_y, cell_x, cell_y, users, Re=6378e3, f=20e9, bw=200e6, noise_power=1 / (1e11)):
        # X and Y coordinates of the cell on the dataset map
        self.map_x = cell_x
        self.map_y = cell_y
        # Latitude and longitude of the cell as per dataset map
        self.latitude = math.pi * (0.5 - cell_y / total_y)
        self.longitude = (cell_x / total_x - 0.5) * 2 * math.pi
        if self.latitude < -5 or self.longitude < -5:
            print("less than 0")
            print(self.longitude, self.latitude)
            print(cell_x, cell_y)
        # Actual area the cell covers on earth (scaled for)
        self.area = 4 * math.pi * Re * Re * math.cos(self.latitude) / (total_x * total_y)
        # X,Y,Z coordinates to the center of the cell (assumed)
        self.x = Re * math.cos(self.latitude) * math.cos(self.longitude)
        self.y = Re * math.cos(self.latitude) * math.sin(self.longitude)
        self.z = Re * math.sin(self.latitude)

        self.users = users  # Population in the cell
        self.f = f  # Frequency used by the cell
        self.bw = bw  # Bandwidth used for the cell
        self.noise_power = noise_power  # Noise power for the cell
        self.rejected = True  # Usefulfor applications process to show if the cell is rejected or accepted
        self.gateway = None  # (groundstation, distance)

    def __repr__(self):
        return 'Users = {}\n area = {} km^2\n longitude = {} deg\n latitude = {} deg\n pos x = {}\n pos y = {}\n pos ' \
               'z = {}\n x position on map = {}\n y position on map = {}'.format(
            self.users,
            '%.2f' % (self.area / 1e6),
            '%.2f' % math.degrees(self.longitude),
            '%.2f' % math.degrees(self.latitude),
            '%.2f' % self.x,
            '%.2f' % self.y,
            '%.2f' % self.z,
            '%.2f' % self.map_x,
            '%.2f' % self.map_y)

    def setGT(self, gateways, maxDistance=60):
        """
        Finds the closest gateway and updates the internal attribute 'self.gateway' as a tuple:
        (Gateway, distance to terminal). If the distance to the closest gateway is less than some maximum
        distance, the cell information is added to the gateway.
        """
        closestGT = (gateways[0], gateways[0].cellDistance(self))
        for gateway in gateways[1:]:
            distanceToGT = gateway.cellDistance(self)
            if distanceToGT < closestGT[1]:
                closestGT = (gateway, distanceToGT)
        self.gateway = closestGT

        if closestGT[1] <= maxDistance:
            closestGT[0].addCell(
                [(math.degrees(self.latitude), math.degrees(self.longitude)), self.users, closestGT[1]])
        else:
            self.users = 0
        return closestGT


# Earth consisting of cells
class Earth:
    def __init__(self, env, img_path, gt_path, constellation, inputParams, deltaT, totalLocations, getRates=False,
                 window=None):
        # Input the population count data
        # img_path = 'Population Map/gpw_v4_population_count_rev11_2020_15_min.tif'

        pop_count_data = Image.open(img_path)

        pop_count = np.array(pop_count_data)
        pop_count[pop_count < 0] = 0  # ensure there are no negative values

        # total image sizes
        [self.total_x, self.total_y] = pop_count_data.size

        self.total_cells = self.total_x * self.total_y
        self.Areas = []  # 存放生成的区域
        # List of all cells stored in a 2d array as per the order in dataset
        self.cells = []
        for i in range(self.total_x):
            self.cells.append([])
            for j in range(self.total_y):
                self.cells[i].append(Cell(self.total_x, self.total_y, i, j, pop_count[j][i]))

        # window is a list with the coordinate bounds of our window of interest
        # format for window = [western longitude, eastern longitude, southern latitude, northern latitude]
        if window is not None:  # if window provided
            # latitude, longitude bounds:
            self.lati = [window[2], window[3]]
            self.longi = [window[0], window[1]]
            # dataset pixel bounds:
            self.windowx = (
                (int)((0.5 + window[0] / 360) * self.total_x), (int)((0.5 + window[1] / 360) * self.total_x))
            self.windowy = (
                (int)((0.5 - window[3] / 180) * self.total_y), (int)((0.5 - window[2] / 180) * self.total_y))
        else:  # set window size as entire world if no window provided
            self.lati = [-90, 90]
            self.longi = [-179, 180]
            self.windowx = (0, self.total_x)
            self.windowy = (0, self.total_y)

        # import gateways from .csv
        self.gateways = []
        self.path = {}
        gateways = pd.read_csv(gt_path)
        self.graph = nx.Graph()

        # 修改：只添加input.csv中指定的网关
        for name in inputParams['Locations']:
            for i, location in enumerate(gateways['Location']):
                if str(name).strip() != '' and str(name) in str(location):
                    gtLati = gateways['Latitude'][i]
                    gtLongi = gateways['Longitude'][i]
                    self.gateways.append(Gateway(name, i, gtLati, gtLongi, self.total_x, self.total_y,
                                                 len(inputParams['Locations']), env, totalLocations, self,
                                                 inputParams['Pathing'][0]))
                    break
        # 打印最终加入仿真的网关名称
        print("最终加入仿真的网关名称:", [gt.name for gt in self.gateways])
        # If only select gateways are needed for generating and receiving, uncomment the below code and set the desired
        # fractions of generators and receivers.
        # Furthermore, replace "self.gateways" with self.generators in the definition of the for loop
        # and self.receivers as the parameter in the "gt.makeFillBlockProcess()" method.

        # self.generatorGTs = self.gateways[:int(len(self.gateways) / 2)]
        # self.receiverGTs = self.gateways[int(len(self.gateways) / 2):]

        # initialise processes to create data Blocks on generator GTs.
        if not getRates:
            for gtIndex, gt in enumerate(self.gateways):
                gt.makeFillBlockProcesses(self.gateways, "totalNumb", gtIndex)

        # initialize fractions table - uncomment if generators and receivers are used.
        # self.fractions = np.zeros([len(self.generatorGTs), len(self.receiverGTs)])

        # create constellation of satellites
        self.LEO = create_Constellation(constellation, env)

        self.pathParam = inputParams['Pathing'][0]

        # Simpy process for handling moving the constellation and the satellites within the constellation
        
        if K == '分层算法':
            self.moveConstellation = env.process(self.moveConstellation_layer(env, deltaT, getRates))
        elif K == 'shorest':
            self.moveConstellation = env.process(self.moveConstellation(env, deltaT, getRates))
        # self.moveConstellation = env.process(self.moveConstellation_layer(env, deltaT, getRates))

    def set_window(self, window):  # function to change/set window for the earth
        """
        Unused function
        """
        self.lati = [window[2], window[3]]
        self.longi = [window[0], window[1]]
        self.windowx = ((int)((0.5 + window[0] / 360) * self.total_x), (int)((0.5 + window[1] / 360) * self.total_x))
        self.windowy = ((int)((0.5 - window[3] / 180) * self.total_y), (int)((0.5 - window[2] / 180) * self.total_y))

    def linkCells2GTs(self, distance):
        """
        Finds the cells that are within the coverage areas of all GTs and links them ensuring that a cell only links to
        a single GT.
        """
        start = time.time()

        # Find cells that are within range of all GTs
        for i, gt in enumerate(self.gateways):
            print("Finding cells within coverage area of GT {} of {}".format(i + 1, len(self.gateways)), end='\r')
            gt.findCellsWithinRange(self, distance)
        print('\r')
        print("Time taken to find cells that are within range of all GTs: {} seconds".format(time.time() - start))

        start = time.time()

        # Add reference for cells to the GT they are closest to
        for cells in self.cells:
            for cell in cells:
                if cell.gateway is not None:
                    cell.gateway[0].addCell([(math.degrees(cell.latitude),
                                              math.degrees(cell.longitude)),
                                             cell.users,
                                             cell.gateway[1]])

        print("Time taken to add cell information to all GTs: {} seconds".format(time.time() - start))
        print()

    def linkSats2GTs(self, method):
        """
        Links GTs to satellites. One satellite is only allowed to link to one GT.
        """
        sats = []
        for orbit in self.LEO:
            for sat in orbit.sats:
                sat.linkedGT = None
                sat.GTDist = None
                sats.append(sat)

        if method == "Greedy":
            for GT in self.gateways:
                GT.orderSatsByDist(self.LEO)
                GT.addRefOnSat()

            for orbit in self.LEO:
                for sat in orbit.sats:
                    if sat.linkedGT is not None:
                        sat.linkedGT.link2Sat(sat.GTDist, sat)
        elif method == "Optimize":
            # make cost matrix
            SxGT = np.array([[99999 for _ in range(len(sats))] for _ in range(len(self.gateways))])
            for i, GT in enumerate(self.gateways):
                GT.orderSatsByDist(self.LEO)
                for val, entry in enumerate(GT.satsOrdered):
                    SxGT[i][entry[2][0]] = val

            # find assignment of GSL which minimizes the cost from the cost matrix
            rowInd, colInd = linear_sum_assignment(SxGT)

            # link satellites and GTs
            for i, GT in enumerate(self.gateways):
                if SxGT[rowInd[i]][colInd[i]] < len(GT.satsOrdered):
                    sat = GT.satsOrdered[SxGT[rowInd[i]][colInd[i]]]
                    GT.link2Sat(sat[0], sat[1])
                else:
                    GT.linkedSat = (None, None)

    def getCellUsers(self):
        """
        Used for plotting the population map.
        """
        temp = []
        for i, cellList in enumerate(self.cells):
            temp.append([])
            for cell in cellList:
                temp[i].append(cell.users)
        return temp

    def updateSatelliteProcessesSimpler(self, graph):
        """
        Can be used for a simpler version of updating the processes on satellites. However, it does not take into
        account that some processes may be able to continue without being stopped. Stopping the processes may lose
        time of the transmission of a block.

        Function which ensures all processes on all satellites are updated after constellation movement. This is done in
        several steps:
            - All blocks waiting to be sent or currently being sent has their paths updated.
            - All processes are stopped and remade according to current links - all transmission progress is lost on
            blocks currently being transmitted.
            - All buffers are emptied and blocks are redistributed to new buffers according to the blocks' arrival time
            at the satellite.
        """

        # update ISL references in all satellites, adjust data rate to GTs and ensure send-processes are correct
        sats = []
        for plane in self.LEO:
            for sat1 in plane.sats:
                sats.append(sat1)
        for plane in self.LEO:
            for sat in plane.sats:

                # remake path for all blocks
                for buffer in sat.sendBufferSatsIntra:
                    for block in buffer[1]:
                        destination = block.destination.name
                        newPath = getShortestPath(sat.ID, destination, self.pathParam, graph)
                        path = None
                        # splice old and new path
                        for i, step in enumerate(block.path):
                            if step[0] == sat.ID:
                                path = block.path[:i] + newPath
                                break
                        if path is None:
                            print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}，使用新路径替代")
                            print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                            print(f"旧路径: {block.path}")
                            print(f"新路径: {newPath}")
                            # 直接使用新路径而不是退出程序
                            path = newPath
                        block.path = path
                for buffer in sat.sendBufferSatsInter:
                    for block in buffer[1]:
                        destination = block.destination.name
                        newPath = getShortestPath(sat.ID, destination, self.pathParam, graph)
                        path = None
                        # splice old and new path
                        for i, step in enumerate(block.path):
                            if step[0] == sat.ID:
                                path = block.path[:i] + newPath
                                break
                        if path is None:
                            print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}，使用新路径替代")
                            print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                            print(f"旧路径: {block.path}")
                            print(f"新路径: {newPath}")
                            # 直接使用新路径而不是退出程序
                            path = newPath
                        block.path = path
                for block in sat.sendBufferGT[1]:
                    destination = block.destination.name
                    newPath = getShortestPath(sat.ID, destination, self.pathParam, graph)
                    path = None
                    # splice old and new path
                    for i, step in enumerate(block.path):
                        if step[0] == sat.ID:
                            path = block.path[:i] + newPath
                            break
                    if path is None:
                        print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}（到GT），使用新路径替代")
                        print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                        print(f"旧路径: {block.path}")
                        print(f"新路径: {newPath}")
                        # 直接使用新路径而不是退出程序
                        path = newPath
                    block.path = path
                for block in sat.tempBlocks:
                    destination = block.destination.name
                    newPath = getShortestPath(sat.ID, destination, self.pathParam, graph)
                    path = None
                    # splice old and new path
                    for i, step in enumerate(block.path):
                        if step[0] == sat.ID:
                            path = block.path[:i] + newPath
                            break
                    if path is None:
                        print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}（来自Temp），使用新路径替代")
                        print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                        print(f"旧路径: {block.path}")
                        print(f"新路径: {newPath}")
                        # 直接使用新路径而不是退出程序
                        path = newPath
                    block.path = path

                # find neighboring satellites
                neighbors = list(nx.neighbors(graph, sat.ID))
                itt = 0
                neighborSats = []
                for sat2 in sats:
                    if sat2.ID in neighbors:
                        dataRate = nx.path_weight(graph, [sat2.ID, sat.ID], "dataRateOG")
                        distance = nx.path_weight(graph, [sat2.ID, sat.ID], "slant_range")
                        neighborSats.append((distance, sat2, dataRate))
                        itt += 1
                        if itt == len(neighbors):
                            break

                sat.intraSats = []
                sat.interSats = []

                # add new satellites as references
                for neighbor in neighborSats:
                    if neighbor[1].in_plane == sat.in_plane:
                        sat.intraSats.append(neighbor)
                    else:
                        sat.interSats.append(neighbor)

                # stop all processes
                for process in sat.sendBlocksSatsInter:
                    process.interrupt()
                for process in sat.sendBlocksSatsIntra:
                    process.interrupt()
                for process in sat.sendBlocksGT:
                    process.interrupt()
                sat.sendBlocksSatsIntra = []
                sat.sendBlocksSatsInter = []
                sat.sendBlocksGT = []

                # add all blocks to list and reset queues
                blocksToDistribute = []
                for buffer in sat.sendBufferSatsIntra:
                    for block in buffer[1]:
                        blocksToDistribute.append((block.checkPoints[-1], block))
                sat.sendBufferSatsIntra = []
                for buffer in sat.sendBufferSatsInter:
                    for block in buffer[1]:
                        blocksToDistribute.append((block.checkPoints[-1], block))
                sat.sendBufferSatsInter = []
                for block in sat.sendBufferGT[1]:
                    blocksToDistribute.append((block.checkPoints[-1], block))
                sat.sendBufferGT = ([sat.env.event()], [])

                # remake all processes
                if sat.linkedGT is not None:
                    sat.adjustDownRate()
                    # make a process for the GSL from sat to GT
                    sat.sendBlocksGT.append(sat.env.process(sat.sendBlock((sat.GTDist, sat.linkedGT), False)))

                for neighbor in sat.intraSats:
                    # make a send buffer for each ISL ([self.env.event()], [DataBlock(0, 0, "0", 0)], 0)
                    sat.sendBufferSatsIntra.append(([sat.env.event()], [], neighbor[1].ID))

                    # make a process for each ISL
                    sat.sendBlocksSatsIntra.append(sat.env.process(sat.sendBlock(neighbor, True, True)))

                for neighbor in sat.interSats:
                    # make a send buffer for each ISL ([self.env.event()], [DataBlock(0, 0, "0", 0)], 0)
                    sat.sendBufferSatsInter.append(([sat.env.event()], [], neighbor[1].ID))

                    # make a process for each ISL
                    sat.sendBlocksSatsInter.append(sat.env.process(sat.sendBlock(neighbor, True, False)))

                # sort blocks by arrival time at satellite
                blocksToDistribute.sort()
                # add blocks to the correct queues based on next step in their path
                # since the blocks list is sorted by arrival time, the order in the new queues is correct
                for block in blocksToDistribute:
                    # get this satellite's index in the blocks path
                    index = None
                    for i, step in enumerate(block[1].path):
                        if sat.ID == step[0]:
                            index = i
                    # 添加安全检查
                    if index is None:
                        print(f"警告：卫星 {sat.ID} 在数据块 {block[1].ID} 的路径中未找到，跳过重分发")
                        print(f"数据块路径: {[step[0] for step in block[1].path]}")
                        continue
                    
                    # check if next step in path is GT (last step in path)
                    if index == len(block[1].path) - 2:
                        # add block to GT send-buffer
                        if not sat.sendBufferGT[0][0].triggered:
                            sat.sendBufferGT[0][0].succeed()
                            sat.sendBufferGT[1].append(block[1])
                        else:
                            newEvent = sat.env.event().succeed()
                            sat.sendBufferGT[0].append(newEvent)
                            sat.sendBufferGT[1].append(block[1])
                    else:
                        # get ID of next sat and find if it is intra or inter
                        ID = None
                        isIntra = False
                        for neighborSat in sat.intraSats:
                            id = neighborSat[1].ID
                            if id == block[1].path[index + 1][0]:
                                ID = neighborSat[1].ID
                                isIntra = True
                        for neighborSat in sat.interSats:
                            id = neighborSat[1].ID
                            if id == block[1].path[index + 1][0]:
                                ID = neighborSat[1].ID

                        if ID is not None:
                            sendBuffer = None
                            # find send-buffer for the satellite
                            if isIntra:
                                for buffer in sat.sendBufferSatsIntra:
                                    if ID == buffer[2]:
                                        sendBuffer = buffer
                            else:
                                for buffer in sat.sendBufferSatsInter:
                                    if ID == buffer[2]:
                                        sendBuffer = buffer

                            # add block to buffer
                            if not sendBuffer[0][0].triggered:
                                sendBuffer[0][0].succeed()
                                sendBuffer[1].append(block[1])
                            else:
                                newEvent = sat.env.event().succeed()
                                sendBuffer[0].append(newEvent)
                                sendBuffer[1].append(block[1])
                        else:
                            print("buffer for next satellite in path could not be found")

    def updateSatelliteProcessesCorrect(self, graph):
        """
        Function which ensures all processes on all satellites are updated after constellation movement. This is done in
        several steps:
            - All blocks waiting to be sent or currently being sent has their paths updated.
            - ISLs are updated with references to new inter-orbit satellites (intra-orbit links do not change).
                - This includes updating buffer if ISL is changed
                - It also includes remaking send-process if ISL is changed
                - Despite intra-orbit links not changing, blocks in an intra-orbit buffer may have to be moved.
            - GSL is updated:
                - Depending on new status - whether the satellite has a GSL or not - and past status - whether the
                satellite had a GSL or not - GSL buffer and process is handled accordingly.
            - All blocks not currently being transmitted to a satellite/GT, which is still present as a ISL or GSL, are
            redistributed to send-buffers according to their arrival time at the satellite.

        This function differentiates from the simple version by allowing continued operation of send-processes after
        constellation movement if the link is not broken.
        """
        sats = []
        for plane in self.LEO:
            for sat1 in plane.sats:
                sats.append(sat1)

        for plane in self.LEO:
            for sat in plane.sats:
                # remake path for all blocks
                for buffer in sat.sendBufferSatsIntra:
                    index = 0
                    while index < len(buffer[1]):
                        block = buffer[1][index]
                        #if block.ID = "":
                        destination = block.destination.name
                        newPath = getShortestPath(sat.ID, destination, self.pathParam, graph)
                        if newPath == -1:
                            sat.dropped_blocksbynoway += 1
                            if len(buffer[0]) == 1:
                                buffer[0].pop(index)
                                buffer[1].pop(index)
                                buffer[0].append(sat.env.event())
                            else:
                                buffer[0].pop(index)
                                buffer[1].pop(index)
                            continue
                        path = None
                        # splice old and new path
                        for i, step in enumerate(block.path):
                            if step[0] == sat.ID:
                                path = block.path[:i] + newPath
                                break
                        if path is None:
                            # print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}，使用新路径替代")
                            # print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                            # print(f"旧路径: {block.path}")
                            # print(f"新路径: {newPath}")
                            # 直接使用新路径而不是退出程序
                            path = newPath
                        block.isNewPath = True
                        block.oldPath = block.path
                        block.newPath = newPath
                        block.path = path
                        index += 1

                for buffer in sat.sendBufferSatsInter:
                    index = 0
                    while index < len(buffer[1]):
                        block = buffer[1][index]
                        #if block.ID = "":
                        destination = block.destination.name
                        newPath = getShortestPath(sat.ID, destination, self.pathParam, graph)
                        if newPath == -1:
                            sat.dropped_blocksbynoway += 1
                            if len(buffer[0]) == 1:
                                buffer[0].pop(index)
                                buffer[1].pop(index)
                                buffer[0].append(sat.env.event())
                            else:
                                buffer[0].pop(index)
                                buffer[1].pop(index)
                            continue
                        path = None
                        # splice old and new path
                        for i, step in enumerate(block.path):
                            if step[0] == sat.ID:
                                path = block.path[:i] + newPath
                                break
                        if path is None:
                            # print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}，使用新路径替代")
                            # print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                            # print(f"旧路径: {block.path}")
                            # print(f"新路径: {newPath}")
                            # 直接使用新路径而不是退出程序
                            path = newPath
                        block.isNewPath = True
                        block.oldPath = block.path
                        block.newPath = newPath
                        block.path = path
                        index += 1

                index = 0
                while index < len(sat.sendBufferGT[1]):
                    block = sat.sendBufferGT[1][index]
                    #if block.ID = "":
                    destination = block.destination.name
                    newPath = getShortestPath(sat.ID, destination, self.pathParam, graph)
                    if newPath == -1:
                        sat.dropped_blocksbynoway += 1
                        if len(sat.sendBufferGT[0]) == 1:
                            sat.sendBufferGT[0].pop(index)
                            sat.sendBufferGT[1].pop(index)
                            sat.sendBufferGT[0].append(sat.env.event())
                        else:
                            sat.sendBufferGT[0].pop(index)
                            sat.sendBufferGT[1].pop(index)
                        continue
                    path = None
                    # splice old and new path
                    for i, step in enumerate(block.path):
                        if step[0] == sat.ID:
                            path = block.path[:i] + newPath
                            break
                    if path is None:
                        # print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}（到GT），使用新路径替代")
                        # print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                        # print(f"旧路径: {block.path}")
                        # print(f"新路径: {newPath}")
                        # 直接使用新路径而不是退出程序
                        path = newPath
                    block.isNewPath = True
                    block.oldPath = block.path
                    block.newPath = newPath
                    block.path = path
                    index += 1

                index = 0
                while index < len(sat.tempBlocks):
                    block = sat.tempBlocks[index]
                    #if block.ID = "":
                    destination = block.destination.name
                    newPath = getShortestPath(sat.ID, destination, self.pathParam, graph)
                    if newPath == -1 or newPath is None:
                        sat.dropped_blocksbynoway += 1
                        block.path = -1
                        if len(sat.tempBlocks[0]) == 1:
                            sat.tempBlocks[0].pop(index)
                            sat.tempBlocks[1].pop(index)
                            sat.tempBlocks[0].append(sat.env.event())
                        else:
                            sat.tempBlocks[0].pop(index)
                            sat.tempBlocks[1].pop(index)
                        continue

                    path = None
                    # splice old and new path
                    for i, step in enumerate(block.path):
                        if step[0] == sat.ID:
                            path = block.path[:i] + newPath
                            break
                    if path is None:
                        # print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}（来自Temp），使用新路径替代")
                        # print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                        # print(f"旧路径: {block.path}")
                        # print(f"新路径: {newPath}")
                        # 直接使用新路径而不是退出程序
                        path = newPath
                    block.isNewPath = True
                    block.oldPath = block.path
                    block.newPath = newPath
                    block.path = path
                    index += 1

                # find neighboring satellites
                neighbors = list(nx.neighbors(graph, sat.ID))
                itt = 0
                neighborSatsInter = []
                for sat2 in sats:
                    if sat2.ID in neighbors:
                        # we only care about the satellite if it is an inter-plane ISL
                        # we assume intra-plane ISLs will not change
                        if sat2.in_plane != sat.in_plane:
                            dataRate = nx.path_weight(graph, [sat2.ID, sat.ID], "dataRateOG")
                            distance = nx.path_weight(graph, [sat2.ID, sat.ID], "slant_range")
                            neighborSatsInter.append((distance, sat2, dataRate))
                        itt += 1
                        if itt == len(neighbors):
                            break
                sat.interSats = neighborSatsInter
                # list of blocks to be redistributed
                blocksToDistribute = []

                ### inter-plane ISLs ###

                sat.newBuffer = [True for _ in range(len(neighborSatsInter))]

                # make a list of False entries for each current neighbor
                sameSats = [False for _ in range(len(neighborSatsInter))]

                buffers = [None for _ in range(len(neighborSatsInter))]
                processes = [None for _ in range(len(neighborSatsInter))]

                # go through each process/buffer
                #   - check if the satellite is still there:
                #       - if it is, change the corresponding False to True, handle blocks and add process and buffer references to temporary list
                #       - if it is not, remove blocks from buffer and stop process
                for bufferIndex, buffer in enumerate(sat.sendBufferSatsInter):
                    # check if the satellite is still there
                    isPresent = False
                    for neighborIndex, neighbor in enumerate(neighborSatsInter):
                        if buffer[2] == neighbor[1].ID:
                            isPresent = True
                            sameSats[neighborIndex] = True

                            ## handle blocks
                            # check if there are blocks in the buffer
                            if buffer[1]:
                                # find index of satellite in block's path
                                index = None
                                for i, step in enumerate(buffer[1][0].path):
                                    if sat.ID == step[0]:
                                        index = i
                                        break

                                # check if next step in path corresponds to buffer's satellite
                                if buffer[1][0].path[index + 1][0] == buffer[2]:
                                    # add all but the first block to redistribution list
                                    for block in buffer[1][1:]:
                                        blocksToDistribute.append((block.checkPoints[-1], block))

                                    # add buffer with only first block present to temp list
                                    buffers[neighborIndex] = (
                                    [sat.env.event().succeed()], [sat.sendBufferSatsInter[bufferIndex][1][0]],
                                    buffer[2])
                                    processes[neighborIndex] = sat.sendBlocksSatsInter[bufferIndex]
                                else:
                                    # add all blocks to redistribution list
                                    for block in buffer[1]:
                                        blocksToDistribute.append((block.checkPoints[-1], block))
                                    # reset buffer
                                    buffers[neighborIndex] = ([sat.env.event()], [], buffer[2])

                                    # reset process
                                    sat.sendBlocksSatsInter[bufferIndex].interrupt()
                                    processes[neighborIndex] = sat.env.process(sat.sendBlock(neighbor, True, False))

                            else:  # there are no blocks in the buffer
                                # add buffer and remake process
                                buffers[neighborIndex] = sat.sendBufferSatsInter[bufferIndex]
                                sat.sendBlocksSatsInter[bufferIndex].interrupt()
                                processes[neighborIndex] = sat.env.process(sat.sendBlock(neighbor, True, False))
                                # sendBlocksSatsInter[bufferIndex]

                            break
                    if not isPresent:
                        # add blocks to redistribution list
                        for block in buffer[1]:
                            blocksToDistribute.append((block.checkPoints[-1], block))
                        # stop process
                        sat.sendBlocksSatsInter[bufferIndex].interrupt()

                # make buffer and process for new neighbors(s)
                # - go through list of previously false entries:
                #   - check  entry for each neighbor:
                #       - if False, create buffer and process for new neighbor
                # - clear temporary list of processes and buffers
                for entryIndex, entry in enumerate(sameSats):
                    if not entry:
                        buffers[entryIndex] = ([sat.env.event()], [], neighborSatsInter[entryIndex][1].ID)
                        processes[entryIndex] = sat.env.process(
                            sat.sendBlock(neighborSatsInter[entryIndex], True, False))

                # overwrite buffers and processes
                sat.sendBlocksSatsInter = processes
                sat.sendBufferSatsInter = buffers

                ### intra-plane ISLs ###
                # check blocks for each buffer
                for bufferIndex, buffer in enumerate(sat.sendBufferSatsIntra):
                    ## handle blocks
                    # check if there are blocks in the buffer
                    if buffer[1]:
                        # find index of satellite in block's path
                        index = None
                        for i, step in enumerate(buffer[1][0].path):
                            if sat.ID == step[0]:
                                index = i
                                break

                        # check if next step in path corresponds to buffer's satellite
                        if buffer[1][0].path[index + 1][0] == buffer[2]:
                            # add all but the first block to redistribution list
                            for block in buffer[1][1:]:
                                blocksToDistribute.append((block.checkPoints[-1], block))

                            # remove all but the first block and event from the buffer
                            length = len(sat.sendBufferSatsIntra[bufferIndex][1]) - 1
                            for _ in range(length):
                                sat.sendBufferSatsIntra[bufferIndex][1].pop(1)
                                sat.sendBufferSatsIntra[bufferIndex][0].pop(1)

                        else:
                            # add all blocks to redistribution list
                            for block in buffer[1]:
                                blocksToDistribute.append((block.checkPoints[-1], block))
                            # reset buffer
                            sat.sendBufferSatsIntra[bufferIndex] = ([sat.env.event()], [], buffer[2])

                            # reset process
                            sat.sendBlocksSatsIntra[bufferIndex].interrupt()
                            sat.sendBlocksSatsIntra[bufferIndex] = sat.env.process(
                                sat.sendBlock(sat.intraSats[bufferIndex], True, True))

                ### GSL ###
                # check if satellite has a linked GT
                if sat.linkedGT is not None:
                    sat.adjustDownRate()

                    # check if it had a sendBlocksGT process
                    if sat.sendBlocksGT:
                        # check if there are any blocks in the buffer
                        if sat.sendBufferGT[1]:
                            # check if linked GT is the same as the destination of first block in sendBufferGT
                            if sat.sendBufferGT[1][0].destination != sat.linkedGT:
                                sat.sendBlocksGT[0].interrupt()
                                sat.sendBlocksGT = []

                                # remove blocks from queue and add to list of blocks which should be redistributed
                                for block in sat.sendBufferGT[1]:
                                    blocksToDistribute.append(
                                        (block.checkPoints[-1], block))  # (latest checkpoint time, block)
                                sat.sendBufferGT = ([sat.env.event()], [])

                                # make new send process for new linked GT
                                sat.sendBlocksGT.append(
                                    sat.env.process(sat.sendBlock((sat.GTDist, sat.linkedGT), False)))
                            else:
                                # keep the first block in the buffer and let process continue
                                for block in sat.sendBufferGT[1][1:]:
                                    blocksToDistribute.append(
                                        (block.checkPoints[-1], block))  # (latest checkpoint time, block)
                                length = len(sat.sendBufferGT[1]) - 1
                                for _ in range(length):
                                    sat.sendBufferGT[1].pop(1)  # pop all but the first block
                                    sat.sendBufferGT[0].pop(1)  # pop all but the first event

                        else:  # there are no blocks in the buffer
                            sat.sendBlocksGT[0].interrupt()
                            sat.sendBlocksGT = []
                            sat.sendBufferGT = ([sat.env.event()], [])
                            # make new send process for new linked GT
                            sat.sendBlocksGT.append(sat.env.process(sat.sendBlock((sat.GTDist, sat.linkedGT), False)))

                    else:  # it had no process running
                        # there should be no blocks in the GT buffer, but just in case - if there are none, then the for loop will not run
                        # remove blocks from queue and add to list of blocks which should be redistributed
                        for block in sat.sendBufferGT[1]:
                            blocksToDistribute.append((block.checkPoints[-1], block))  # (latest checkpoint time, block)
                        sat.sendBufferGT = ([sat.env.event()], [])

                        # make new send process for new linked GT
                        sat.sendBlocksGT.append(sat.env.process(sat.sendBlock((sat.GTDist, sat.linkedGT), False)))

                else:  # no linked GT
                    # check if there is a sendBlocksGT process
                    if sat.sendBlocksGT:
                        sat.sendBlocksGT[0].interrupt()
                        sat.sendBlocksGT = []

                        # remove blocks from queue and add to list of blocks which should be redistributed
                        for block in sat.sendBufferGT[1]:
                            blocksToDistribute.append((block.checkPoints[-1], block))  # (latest checkpoint time, block)
                        sat.sendBufferGT = ([sat.env.event()], [])

                # sort blocks by arrival time at satellite
                blocksToDistribute.sort(key=lambda x: x[0])
                # add blocks to the correct queues based on next step in their path
                # since the blocks list is sorted by arrival time, the order in the new queues is correct
                for block in blocksToDistribute:
                    # get this satellite's index in the blocks path
                    index = None
                    for i, step in enumerate(block[1].path):
                        if sat.ID == step[0]:
                            index = i
                    # 添加安全检查
                    if index is None:
                        print(f"警告：卫星 {sat.ID} 在数据块 {block[1].ID} 的路径中未找到，跳过重分发")
                        print(f"数据块路径: {[step[0] for step in block[1].path]}")
                        continue
                    # check if next step in path is GT (last step in path)
                    if index == len(block[1].path) - 2:
                        # add block to GT send-buffer
                        if not sat.sendBufferGT[0][0].triggered:
                            sat.sendBufferGT[0][0].succeed()
                            sat.sendBufferGT[1].append(block[1])
                        else:
                            newEvent = sat.env.event().succeed()
                            sat.sendBufferGT[0].append(newEvent)
                            sat.sendBufferGT[1].append(block[1])
                    else:
                        # get ID of next sat and find if it is intra or inter
                        ID = None
                        isIntra = False
                        for neighborSat in sat.intraSats:
                            id = neighborSat[1].ID
                            if id == block[1].path[index + 1][0]:
                                ID = neighborSat[1].ID
                                isIntra = True
                        for neighborSat in sat.interSats:
                            id = neighborSat[1].ID
                            if id == block[1].path[index + 1][0]:
                                ID = neighborSat[1].ID

                        if ID is not None:
                            sendBuffer = None
                            # find send-buffer for the satellite
                            if isIntra:
                                for buffer in sat.sendBufferSatsIntra:
                                    if ID == buffer[2]:
                                        sendBuffer = buffer
                            else:
                                for buffer in sat.sendBufferSatsInter:
                                    if ID == buffer[2]:
                                        sendBuffer = buffer

                            # add block to buffer
                            if not sendBuffer[0][0].triggered:
                                sendBuffer[0][0].succeed()
                                sendBuffer[1].append(block[1])
                            else:
                                newEvent = sat.env.event().succeed()
                                sendBuffer[0].append(newEvent)
                                sendBuffer[1].append(block[1])
                        else:
                            print("buffer for next satellite in path could not be found")

    def updateGTPaths(self):
        """
        Updates all paths for all GTs going to all other GTs and ensures that all blocks waiting to be sent has the
        correct path.
        """
        # make new paths for all GTs
        for GT in self.gateways:
            for destination in self.gateways:
                if GT != destination:
                    if destination.linkedSat[0] is not None and GT.linkedSat[0] is not None:
                        path = getShortestPath(GT.name, destination.name, self.pathParam, GT.graph)
                        GT.paths.update({destination.name: path})
                    else:
                        GT.paths.update({destination.name: []})

            # update paths for all blocks in send-buffer
            for block in GT.sendBuffer[1]:
                block.path = GT.paths[block.destination.name]
                block.isNewPath = True

    def updateGTPaths_layer(self, graph):
        """
        Updates all paths for all GTs going to all other GTs and ensures that all blocks waiting to be sent has the
        correct path.
        """
        # make new paths for all GTs
        for GT in self.gateways:
            for destination in self.gateways:
                if GT != destination:
                    if destination.linkedSat[0] is not None and GT.linkedSat[0] is not None:
                        # path = getShortestPath(GT.name, destination.name, self.pathParam, GT.graph)
                        path = layer_routing(self, graph, GT, destination)  # todo
                        GT.paths.update({destination.name: path})
                    else:
                        GT.paths.update({destination.name: []})

            # update paths for all blocks in send-buffer
            for block in GT.sendBuffer[1]:
                block.path = GT.paths[block.destination.name]
                block.isNewPath = True

    def getGSLDataRates(self):
        upDataRates = []
        downDataRates = []
        for GT in self.gateways:
            if GT.linkedSat[0] is not None:
                upDataRates.append(GT.dataRate)

        for orbit in self.LEO:
            for satellite in orbit.sats:
                if satellite.linkedGT is not None:
                    downDataRates.append(satellite.downRate)

        return upDataRates, downDataRates

    def getISLDataRates(self):
        interDataRates = []
        highRates = 0
        for orbit in self.LEO:
            for satellite in orbit.sats:
                for satData in satellite.interSats:
                    if satData[2] > 3e9:
                        highRates += 1
                    interDataRates.append(satData[2])
        return interDataRates

    def getFlowValues(self):
        block = DataBlock(self, self.gateways[0], str(1) + "_" + str(1) + "_" + str(1), 1)
        rates = np.ndarray((len(self.gateways), len(self.gateways)))
        for transmitterId, transmitter in enumerate(self.gateways):
            for receiverId, receiver in enumerate(self.gateways):
                if receiver != transmitter:
                    _, flow = transmitter.timeToFullBlock(block, "totalNumb", None)
                    rates[transmitterId, receiverId] = flow
                else:
                    rates[transmitterId, receiverId] = 0
        np.savetxt("./Example_Code/SimulationRates.csv", rates, delimiter=",")

    def setReceiveFractions(self):
        """
        Currently unused, and should be likely be reworked if needed. The current implementation does not diveide
        resources evenly or fairly.

        This function creates the table used for dividing the generated data to the different receiver gts. This
        function must be called after each gt has had its data rate calculated, so we can ensure that we are adhering
        to flow constraints for uplink and downlink.
        """
        fractions = np.zeros([len(self.generatorGTs), len(self.receiverGTs)])

        traffic = [0 for _ in range(len(self.receiverGTs))]

        # fill fractions table
        for transmitterIndex, transmitter in enumerate(self.generatorGTs):
            for receiverIndex, receiver in enumerate(self.receiverGTs):
                # ensure that downlink is not overloaded
                if traffic[receiverIndex] + transmitter.totalAvgFlow * (1 / (len(self.receiverGTs))) > \
                        receiver.linkedSat[1].downRate:

                    frac = (receiver.linkedSat[1].downRate - traffic[receiverIndex]) / transmitter.totalAvgFlow

                    fractions[transmitterIndex, receiverIndex] = frac

                    traffic[receiverIndex] += receiver.linkedSat[1].downRate - traffic[receiverIndex]
                else:
                    traffic[receiverIndex] += transmitter.totalAvgFlow * (1 / (len(self.receiverGTs)))
                    fractions[transmitterIndex, receiverIndex] = 1 / (len(self.receiverGTs))

        for receiverIndex, receiver in enumerate(self.receiverGTs):
            if traffic[receiverIndex] > receiver.linkedSat[1].downRate:
                print("error")
                print(receiver)
                print(receiver.linkedSat[1].downRate)
                print(traffic[receiverIndex])

        self.fractions = fractions

    def moveConstellation(self, env, deltaT=3600, getRates=False):
        """
        Simpy process function:

        Moves the constellations in terms of the Earth's rotation and moves the satellites within the constellations.
        The movement is based on the time that has passed since last constellation movement and is defined by the
        "deltaT" variable.

        After the satellites have been moved a process of re-linking all links, both GSLs and ISLs, is conducted where
        the paths for all blocks are re-made, the blocks are moved (if necessary) to the correct buffers, and all
        processes managing the send-buffers are checked to ensure they will still work correctly.
        """

        # Get the data rate for a intra plane ISL - used for testing
        if getRates:
            intraRate.append(self.LEO[0].sats[0].intraSats[0][2])

        while True:
            if getRates:
                # get data rates for all inter plane ISLs and all GSLs (up and down) - used for testing
                upDataRates, downDataRates = self.getGSLDataRates()
                inter = self.getISLDataRates()

                for val in upDataRates:
                    upGSLRates.append(val)

                for val in downDataRates:
                    downGSLRates.append(val)

                for val in inter:
                    interRates.append(val)

            yield env.timeout(deltaT)

            # clear satellite references on all GTs
            for GT in self.gateways:
                GT.satsOrdered = []
                GT.linkedSat = (None, None)

            # rotate constellation and satellites
            for constellation in self.LEO:
                constellation.rotate(deltaT)
            # relink satellites and GTs
            self.linkSats2GTs("Optimize")
            # 假设 earth1 是你的 Earth 实例
            for plane in self.LEO:
                for sat in plane.sats:
                    if sat.linkedGT is not None:
                        sat.max_queue_length = 20000000000  # 网关直连卫星
                    else:
                        sat.max_queue_length = LOAD_THRESHOLD  # 其他卫星

            # create new graph and add references to all GTs for every rotation
            graph = createGraph(self)
            #graph = degrade_random_satellite_links(graph, num_satellites=400, degrade_factor=0.5)
            self.graph = graph
            for GT in self.gateways:
                GT.graph = graph

            self.updateSatelliteProcessesCorrect(graph)

            self.updateGTPaths()

    def updateSatelliteProcessesCorrect_layer(self, graph):
        """
        Function which ensures all processes on all satellites are updated after constellation movement. This is done in
        several steps:
            - All blocks waiting to be sent or currently being sent has their paths updated.
            - ISLs are updated with references to new inter-orbit satellites (intra-orbit links do not change).
                - This includes updating buffer if ISL is changed
                - It also includes remaking send-process if ISL is changed
                - Despite intra-orbit links not changing, blocks in an intra-orbit buffer may have to be moved.
            - GSL is updated:
                - Depending on new status - whether the satellite has a GSL or not - and past status - whether the
                satellite had a GSL or not - GSL buffer and process is handled accordingly.
            - All blocks not currently being transmitted to a satellite/GT, which is still present as a ISL or GSL, are
            redistributed to send-buffers according to their arrival time at the satellite.

        This function differentiates from the simple version by allowing continued operation of send-processes after
        constellation movement if the link is not broken.
            """
        # 每次更新卫星进程时，需要检测所有网关是否链接这卫星

        for GT in self.gateways:
            if GT.linkedSat[0] is not None:
                print(f"网关 {GT.name} 链接卫星 {GT.linkedSat[0]}，{GT.linkedSat[1].ID}")
            else:
                print(f"网关 {GT.ID} 未链接卫星")
        # 检验

        sats = []
        for plane in self.LEO:
            for sat1 in plane.sats:
                sats.append(sat1)

        for plane in self.LEO:
            for sat in plane.sats:
                # remake path for all blocks
                for buffer in sat.sendBufferSatsIntra:
                    index = 0
                    while index < len(buffer[1]):
                        block = buffer[1][index]
                        destination = block.destination
                        newPath = layer_routing(self, graph, sat, destination)
                        if newPath == -1 or newPath is None:
                            sat.dropped_blocksbynoway += 1
                            print(f"Satellite {sat.ID} 丢弃数据包 {block.ID}，destination:{destination}路径为空")
                            if len(buffer[0]) == 1:
                                buffer[0].pop(index)
                                buffer[1].pop(index)
                                buffer[0].append(sat.env.event())
                            else:
                                buffer[0].pop(index)
                                buffer[1].pop(index)
                            continue
                        path = None
                        # splice old and new path
                        for i, step in enumerate(block.path):
                            if step[0] == sat.ID:
                                path = block.path[:i] + newPath
                                break
                        if path is None:
                            print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}，使用新路径替代")
                            print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                            print(f"旧路径: {block.path}")
                            print(f"新路径: {newPath}")
                            # 直接使用新路径而不是退出程序
                            path = newPath
                        block.isNewPath = True
                        block.oldPath = block.path
                        block.newPath = newPath
                        block.path = path
                        index += 1

                for buffer in sat.sendBufferSatsInter:
                    index = 0
                    while index < len(buffer[1]):
                        block = buffer[1][index]
                        destination = block.destination
                        newPath = layer_routing(self, graph, sat, destination)
                        if newPath == -1 or newPath is None or block.path == -1:
                            sat.dropped_blocksbynoway += 1
                            print(f"Satellite {sat.ID} 丢弃数据包 {block.ID}，destination:{destination}路径为空")
                            if len(buffer[0]) == 1:
                                buffer[0].pop(index)
                                buffer[1].pop(index)
                                buffer[0].append(sat.env.event())
                            else:
                                buffer[0].pop(index)
                                buffer[1].pop(index)
                            continue
                        path = None
                        # splice old and new path
                        for i, step in enumerate(block.path):
                            if step[0] == sat.ID:
                                path = block.path[:i] + newPath
                                break
                        if path is None:
                            print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}，使用新路径替代")
                            print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                            print(f"旧路径: {block.path}")
                            print(f"新路径: {newPath}")
                            # 直接使用新路径而不是退出程序
                            path = newPath
                        block.isNewPath = True
                        block.oldPath = block.path
                        block.newPath = newPath
                        block.path = path
                        index += 1

                index = 0
                while index < len(sat.sendBufferGT[1]):
                    block = sat.sendBufferGT[1][index]
                    destination = block.destination

                    newPath = layer_routing(self, graph, sat, destination)
                    if newPath == -1 or newPath is None:
                        sat.dropped_blocksbynoway += 1
                        print(f"Satellite {sat.ID} 丢弃数据包 {block.ID}，destination:{destination}路径为空")
                        if len(sat.sendBufferGT[0]) == 1:
                            sat.sendBufferGT[0].pop(index)
                            sat.sendBufferGT[1].pop(index)
                            sat.sendBufferGT[0].append(sat.env.event())
                        else:
                            sat.sendBufferGT[0].pop(index)
                            sat.sendBufferGT[1].pop(index)
                        continue
                    path = None
                    # splice old and new path
                    for i, step in enumerate(block.path):
                        if step[0] == sat.ID:
                            path = block.path[:i] + newPath
                            break
                    if path is None:
                        print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}（到GT），使用新路径替代")
                        print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                        print(f"旧路径: {block.path}")
                        print(f"新路径: {newPath}")
                        # 直接使用新路径而不是退出程序
                        path = newPath
                    block.isNewPath = True
                    block.oldPath = block.path
                    block.newPath = newPath
                    block.path = path
                    index += 1

                index = 0
                while index < len(sat.tempBlocks):
                    block = sat.tempBlocks[index]
                    destination = block.destination
                    newPath = layer_routing(self, graph, sat, destination)

                    if newPath == -1 or newPath is None:
                        sat.dropped_blocksbynoway += 1
                        print(f"Satellite {sat.ID} 丢弃数据包 {block.ID}，destination:{destination}路径为空")
                        block.path = -1
                        sat.tempBlocks.pop(index)
                        # 注意这里不要index += 1，因为pop后下一个block会自动移到当前位置
                        continue

                    path = None
                    # splice old and new path
                    for i, step in enumerate(block.path):
                        if step[0] == sat.ID:
                            path = block.path[:i] + newPath
                            break
                    if path is None:
                        print(f"WARNING: 无法在旧路径中找到卫星 {sat.ID}（来自Temp），使用新路径替代")
                        print(f"数据块: {block.ID}, 目的地: {block.destination.name}")
                        print(f"旧路径: {block.path}")
                        print(f"新路径: {newPath}")
                        # 直接使用新路径而不是退出程序
                        path = newPath
                    block.isNewPath = True
                    block.oldPath = block.path
                    block.newPath = newPath
                    block.path = path
                    index += 1

                # find neighboring satellites
                neighbors = list(nx.neighbors(graph, sat.ID))
                itt = 0
                neighborSatsInter = []
                for sat2 in sats:
                    if sat2.ID in neighbors:
                        # we only care about the satellite if it is an inter-plane ISL
                        # we assume intra-plane ISLs will not change
                        if sat2.in_plane != sat.in_plane:
                            dataRate = nx.path_weight(graph, [sat2.ID, sat.ID], "dataRateOG")
                            distance = nx.path_weight(graph, [sat2.ID, sat.ID], "slant_range")
                            neighborSatsInter.append((distance, sat2, dataRate))
                        itt += 1
                        if itt == len(neighbors):
                            break
                sat.interSats = neighborSatsInter
                # list of blocks to be redistributed
                blocksToDistribute = []

                ### inter-plane ISLs ###

                sat.newBuffer = [True for _ in range(len(neighborSatsInter))]

                # make a list of False entries for each current neighbor
                sameSats = [False for _ in range(len(neighborSatsInter))]

                buffers = [None for _ in range(len(neighborSatsInter))]
                processes = [None for _ in range(len(neighborSatsInter))]

                # go through each process/buffer
                #   - check if the satellite is still there:
                #       - if it is, change the corresponding False to True, handle blocks and add process and buffer references to temporary list
                #       - if it is not, remove blocks from buffer and stop process
                for bufferIndex, buffer in enumerate(sat.sendBufferSatsInter):
                    # check if the satellite is still there
                    isPresent = False
                    for neighborIndex, neighbor in enumerate(neighborSatsInter):
                        if buffer[2] == neighbor[1].ID:
                            isPresent = True
                            sameSats[neighborIndex] = True

                            ## handle blocks
                            # check if there are blocks in the buffer
                            if buffer[1]:
                                # find index of satellite in block's path
                                index = None
                                for i, step in enumerate(buffer[1][0].path):
                                    if sat.ID == step[0]:
                                        index = i
                                        break

                                # check if next step in path corresponds to buffer's satellite
                                if buffer[1][0].path[index + 1][0] == buffer[2]:
                                    # add all but the first block to redistribution list
                                    for block in buffer[1][1:]:
                                        blocksToDistribute.append((block.checkPoints[-1], block))

                                    # add buffer with only first block present to temp list
                                    buffers[neighborIndex] = (
                                    [sat.env.event().succeed()], [sat.sendBufferSatsInter[bufferIndex][1][0]],
                                    buffer[2])
                                    processes[neighborIndex] = sat.sendBlocksSatsInter[bufferIndex]
                                else:
                                    # add all blocks to redistribution list
                                    for block in buffer[1]:
                                        blocksToDistribute.append((block.checkPoints[-1], block))
                                    # reset buffer
                                    buffers[neighborIndex] = ([sat.env.event()], [], buffer[2])

                                    # reset process
                                    sat.sendBlocksSatsInter[bufferIndex].interrupt()
                                    processes[neighborIndex] = sat.env.process(sat.sendBlock(neighbor, True, False))

                            else:  # there are no blocks in the buffer
                                # add buffer and remake process
                                buffers[neighborIndex] = sat.sendBufferSatsInter[bufferIndex]
                                sat.sendBlocksSatsInter[bufferIndex].interrupt()
                                processes[neighborIndex] = sat.env.process(sat.sendBlock(neighbor, True, False))
                                # sendBlocksSatsInter[bufferIndex]

                            break
                    if not isPresent:
                        # add blocks to redistribution list
                        for block in buffer[1]:
                            blocksToDistribute.append((block.checkPoints[-1], block))
                        # stop process
                        sat.sendBlocksSatsInter[bufferIndex].interrupt()

                # make buffer and process for new neighbors(s)
                # - go through list of previously false entries:
                #   - check  entry for each neighbor:
                #       - if False, create buffer and process for new neighbor
                # - clear temporary list of processes and buffers
                for entryIndex, entry in enumerate(sameSats):
                    if not entry:
                        buffers[entryIndex] = ([sat.env.event()], [], neighborSatsInter[entryIndex][1].ID)
                        processes[entryIndex] = sat.env.process(
                            sat.sendBlock(neighborSatsInter[entryIndex], True, False))

                # overwrite buffers and processes
                sat.sendBlocksSatsInter = processes
                sat.sendBufferSatsInter = buffers

                ### intra-plane ISLs ###
                # check blocks for each buffer
                for bufferIndex, buffer in enumerate(sat.sendBufferSatsIntra):
                    ## handle blocks
                    # check if there are blocks in the buffer
                    if buffer[1]:
                        # find index of satellite in block's path
                        index = None
                        for i, step in enumerate(buffer[1][0].path):
                            if sat.ID == step[0]:
                                index = i
                                break

                        # check if next step in path corresponds to buffer's satellite
                        if buffer[1][0].path[index + 1][0] == buffer[2]:
                            # add all but the first block to redistribution list
                            for block in buffer[1][1:]:
                                blocksToDistribute.append((block.checkPoints[-1], block))

                            # remove all but the first block and event from the buffer
                            length = len(sat.sendBufferSatsIntra[bufferIndex][1]) - 1
                            for _ in range(length):
                                sat.sendBufferSatsIntra[bufferIndex][1].pop(1)
                                sat.sendBufferSatsIntra[bufferIndex][0].pop(1)

                        else:
                            # add all blocks to redistribution list
                            for block in buffer[1]:
                                blocksToDistribute.append((block.checkPoints[-1], block))
                            # reset buffer
                            sat.sendBufferSatsIntra[bufferIndex] = ([sat.env.event()], [], buffer[2])

                            # reset process
                            sat.sendBlocksSatsIntra[bufferIndex].interrupt()
                            sat.sendBlocksSatsIntra[bufferIndex] = sat.env.process(
                                sat.sendBlock(sat.intraSats[bufferIndex], True, True))

                ### GSL ###
                # check if satellite has a linked GT
                if sat.linkedGT is not None:
                    sat.adjustDownRate()

                    # check if it had a sendBlocksGT process
                    if sat.sendBlocksGT:
                        # check if there are any blocks in the buffer
                        if sat.sendBufferGT[1]:
                            # check if linked GT is the same as the destination of first block in sendBufferGT
                            if sat.sendBufferGT[1][0].destination != sat.linkedGT:
                                sat.sendBlocksGT[0].interrupt()
                                sat.sendBlocksGT = []

                                # remove blocks from queue and add to list of blocks which should be redistributed
                                for block in sat.sendBufferGT[1]:
                                    blocksToDistribute.append(
                                        (block.checkPoints[-1], block))  # (latest checkpoint time, block)
                                sat.sendBufferGT = ([sat.env.event()], [])

                                # make new send process for new linked GT
                                sat.sendBlocksGT.append(
                                    sat.env.process(sat.sendBlock((sat.GTDist, sat.linkedGT), False)))
                            else:
                                # keep the first block in the buffer and let process continue
                                for block in sat.sendBufferGT[1][1:]:
                                    blocksToDistribute.append(
                                        (block.checkPoints[-1], block))  # (latest checkpoint time, block)
                                length = len(sat.sendBufferGT[1]) - 1
                                for _ in range(length):
                                    sat.sendBufferGT[1].pop(1)  # pop all but the first block
                                    sat.sendBufferGT[0].pop(1)  # pop all but the first event

                        else:  # there are no blocks in the buffer
                            sat.sendBlocksGT[0].interrupt()
                            sat.sendBlocksGT = []
                            sat.sendBufferGT = ([sat.env.event()], [])
                            # make new send process for new linked GT
                            sat.sendBlocksGT.append(sat.env.process(sat.sendBlock((sat.GTDist, sat.linkedGT), False)))

                    else:  # it had no process running
                        # there should be no blocks in the GT buffer, but just in case - if there are none, then the for loop will not run
                        # remove blocks from queue and add to list of blocks which should be redistributed
                        for block in sat.sendBufferGT[1]:
                            blocksToDistribute.append((block.checkPoints[-1], block))  # (latest checkpoint time, block)
                        sat.sendBufferGT = ([sat.env.event()], [])

                        # make new send process for new linked GT
                        sat.sendBlocksGT.append(sat.env.process(sat.sendBlock((sat.GTDist, sat.linkedGT), False)))

                else:  # no linked GT
                    # check if there is a sendBlocksGT process
                    if sat.sendBlocksGT:
                        sat.sendBlocksGT[0].interrupt()
                        sat.sendBlocksGT = []

                        # remove blocks from queue and add to list of blocks which should be redistributed
                        for block in sat.sendBufferGT[1]:
                            blocksToDistribute.append((block.checkPoints[-1], block))  # (latest checkpoint time, block)
                        sat.sendBufferGT = ([sat.env.event()], [])

                # sort blocks by arrival time at satellite
                blocksToDistribute.sort(key=lambda x: x[0])
                # add blocks to the correct queues based on next step in their path
                # since the blocks list is sorted by arrival time, the order in the new queues is correct
                for block in blocksToDistribute:
                    # get this satellite's index in the blocks path
                    index = None
                    for i, step in enumerate(block[1].path):
                        if sat.ID == step[0]:
                            index = i

                    # check if next step in path is GT (last step in path)
                    if index == len(block[1].path) - 2:
                        # add block to GT send-buffer
                        if not sat.sendBufferGT[0][0].triggered:
                            sat.sendBufferGT[0][0].succeed()
                            sat.sendBufferGT[1].append(block[1])
                        else:
                            newEvent = sat.env.event().succeed()
                            sat.sendBufferGT[0].append(newEvent)
                            sat.sendBufferGT[1].append(block[1])
                    else:
                        # get ID of next sat and find if it is intra or inter
                        ID = None
                        isIntra = False
                        for neighborSat in sat.intraSats:
                            id = neighborSat[1].ID
                            if id == block[1].path[index + 1][0]:
                                ID = neighborSat[1].ID
                                isIntra = True
                        for neighborSat in sat.interSats:
                            id = neighborSat[1].ID
                            if id == block[1].path[index + 1][0]:
                                ID = neighborSat[1].ID

                        if ID is not None:
                            sendBuffer = None
                            # find send-buffer for the satellite
                            if isIntra:
                                for buffer in sat.sendBufferSatsIntra:
                                    if ID == buffer[2]:
                                        sendBuffer = buffer
                            else:
                                for buffer in sat.sendBufferSatsInter:
                                    if ID == buffer[2]:
                                        sendBuffer = buffer

                            # add block to buffer
                            if not sendBuffer[0][0].triggered:
                                sendBuffer[0][0].succeed()
                                sendBuffer[1].append(block[1])
                            else:
                                newEvent = sat.env.event().succeed()
                                sendBuffer[0].append(newEvent)
                                sendBuffer[1].append(block[1])
                        else:
                            print("buffer for next satellite in path could not be found")

    def moveConstellation_layer(self, env, deltaT=3600, getRates=False):
        """
        Simpy process function:
        Moves the constellations in terms of the Earth's rotation and moves the satellites within the constellations.
        The movement is based on the time that has passed since last constellation movement and is defined by the
        "deltaT" variable.
        After the satellites have been moved a process of re-linking all links, both GSLs and ISLs, is conducted where
        the paths for all blocks are re-made, the blocks are moved (if necessary) to the correct buffers, and all
        processes managing the send-buffers are checked to ensure they will still work correctly.
        """
        # Get the data rate for a intra plane ISL - used for testing
        if getRates:
            intraRate.append(self.LEO[0].sats[0].intraSats[0][2])

        while True:
            if getRates:
                # get data rates for all inter plane ISLs and all GSLs (up and down) - used for testing
                upDataRates, downDataRates = self.getGSLDataRates()
                inter = self.getISLDataRates()

                for val in upDataRates:
                    upGSLRates.append(val)

                for val in downDataRates:
                    downGSLRates.append(val)

                for val in inter:
                    interRates.append(val)

            yield env.timeout(deltaT)

            # 清理所有GT的satsOrdered和linkedSath还有原有路径
            for GT in self.gateways:
                GT.satsOrdered = []
                GT.linkedSat = (None, None)
                GT.paths = {}
            # 清理所有Area的路由表和卫星列表
            for area in self.Areas:
                area.intra_routing_table = {}
                area.inter_routing_table = {}
                area.satellites = []
                # 如有其他临时属性，也可在此清空
            # 清理所有卫星的关联（如有）
            if hasattr(self, 'satellites'):
                for sat in self.satellites:
                    if hasattr(sat, 'linkedGT'):
                        sat.linkedGT = None
                    if hasattr(sat, 'neighbors'):
                        sat.neighbors = []
                    if hasattr(sat, 'in_Area'):
                        sat.in_Area = None
            # 数据包缓冲区等已在 updateSatelliteProcessesCorrect(graph) 中清理，这里无需重复清理

            # rotate constellation and satellites
            for constellation in self.LEO:
                constellation.rotate(deltaT)

            # relink satellites and GTs
            self.linkSats2GTs("Optimize")

            # 假设 earth1 是你的 Earth 实例
            for plane in self.LEO:
                for sat in plane.sats:
                    if sat.linkedGT is not None:
                        sat.max_queue_length = 20000000  # 网关直连卫星
                    else:
                        sat.max_queue_length = LOAD_THRESHOLD  # 其他卫星

            # create new graph and add references to all GTs for every rotation
            graph = createGraph(self)
            #graph = degrade_random_satellite_links(graph, num_satellites=400, degrade_factor=0.5)
            self.graph = graph
            for GT in self.gateways:
                GT.graph = graph
            # 好确保上面都清理干净了，下面重新建立layer-routing算法所需要的
            # area和路由表的计算参考初始化方法initialize当中的做法
            # 清理完毕后，重新建立分层路由相关结构
            self.Areas = []
            self.path = {}
            areas = {}
            # 分区域方法：经纬度划分18个区域
            for area_id in range(18):
                area = Area(area_id)
                area.assign_areas_to_sats1(self)
                areas[area_id] = area
                self.Areas.append(area)
            # 以上完成了区域的划分和对Area进行卫星对象的添加
            areas
            # 将卫星纳入划分出的区域Area 通过卫星的属性in_Area 来返回所在区域ID
            for area in self.Areas:
                area.create_area_graph(self, graph)  # 创建区域内的图 TODO
                # 1.获取所有区域内部的边界卫星
                area.find_boundary_sats_for_area(graph)  # Todo
            # 创建区域间的图 TODO
            Area_g = build_area_graph(self.Areas, graph)  # 创建两个区域间的图
            
            # 调试：检查区域间连接情况
            for area1_id, area2_id in Area_g.edges():
                edge_data = Area_g[area1_id][area2_id]
                print(f"DEBUG: 区域 {area1_id} <-> {area2_id}, 链路数: {edge_data.get('link_count', 0)}")
            
            # 检查每个区域的边界卫星数量
            for area in self.Areas:
                print(f"DEBUG: 区域 {area.area_id} 有 {len(area.boundary_sats)} 个边界卫星, 总卫星数: {len(area.sat_list)}")

            no_graph_areas = []
            for area in self.Areas:
                if area.graph is None:
                    no_graph_areas.append(area.area_id)
                    continue
                for src in area.graph.nodes:
                    area.intra_routing_table[src] = {}
                    for dst in area.graph.nodes:
                        if src != dst:
                            path = fast_diverse_paths(area.graph, src, dst, k=2, weight=W, penalty=1.1)
                            area.intra_routing_table[src][dst] = path
                            if area.intra_routing_table[src][dst] == []:
                                path = nx.shortest_path(graph, src, dst, weight=W)
                                area.intra_routing_table[src][dst] = path
                            if area.intra_routing_table[src][dst] == []:
                                print(f"1111区域内{area.area_id}路径由于不存在路径为空{src}到{dst}")

            # 接下来需要计算区域间的路由表区间的图：Area_g
            for area in self.Areas:
                area.inter_routing_table[area.area_id] = {}
                # area.next_hop_table = {}
                for target_area in self.Areas:
                    if area.area_id != target_area.area_id:
                        # 尝试用多种权重计算区域间路径
                        path = fast_diverse_paths(Area_g, area.area_id, target_area.area_id, k=2, weight=W, penalty=1.1)
                        area.inter_routing_table[area.area_id][target_area.area_id] = path
                        
                        # 如果第一次计算失败，尝试其他权重
                        if area.inter_routing_table[area.area_id][target_area.area_id] == []:
                            try:
                                # 回退1: 尝试用slant_range权重
                                path = nx.shortest_path(Area_g, area.area_id, target_area.area_id, weight='slant_range')
                                area.inter_routing_table[area.area_id][target_area.area_id] = [path]
                                print(f"DEBUG: 区域{area.area_id}到{target_area.area_id}使用slant_range权重找到路径")
                            except:
                                try:
                                    # 回退2: 不使用权重（跳数最少）
                                    path = nx.shortest_path(Area_g, area.area_id, target_area.area_id)
                                    area.inter_routing_table[area.area_id][target_area.area_id] = [path]
                                    print(f"DEBUG: 区域{area.area_id}到{target_area.area_id}使用跳数最少找到路径")
                                except:
                                    print(f"ERROR: 区域间路径完全找不到{area.area_id}到{target_area.area_id}")
                                    area.inter_routing_table[area.area_id][target_area.area_id] = []

            # 好接下来修改卫星缓冲区的重新分配寻路逻辑
            self.updateSatelliteProcessesCorrect_layer(graph)

            self.updateGTPaths_layer(graph)

    def testFlowConstraint1(self, graph):
        highestDist = (0, 0)
        for GT in self.gateways:
            if 1 / GT.linkedSat[0] > highestDist[0]:
                highestDist = (1 / GT.linkedSat[0], GT)

        lowestDist = (1 / highestDist[0], highestDist[1])

        toolargeDists = []

        for (u, v, c) in graph.edges.data("slant_range"):
            if c > lowestDist[0]:
                toolargeDists.append((u, v, c))

        print("number of edges with too large distance: {}".format(len(toolargeDists)))

    def testFlowConstraint2(self, graph):
        edgeWeights = nx.get_edge_attributes(graph, "slant_range")
        totalFailed = 0

        for GT in self.gateways[1:]:
            failed = False
            path = getShortestPath(self.gateways[0].name, GT.name, 'slant_range', graph)
            try:
                firstStep = GT.linkedSat[0]
            except KeyError:
                firstStep = edgeWeights[(path[1][0], path[0][0])]

            for index in range(1, len(path) - 2):
                try:
                    if edgeWeights[(path[index][0], path[index + 1][0])] > firstStep:
                        failed = True
                except KeyError:
                    if edgeWeights[(path[index + 1][0], path[index][0])] > firstStep:
                        failed = True
            if failed:
                print("{} could not create a path which adheres to flow constraints".format(GT.name))
                totalFailed += 1

        print("number of GT paths that cannot meet flow restraints: {}".format(totalFailed))

    def plotMap(self, plotGT=True, plotSat=True, path=None, bottleneck=None):
        plt.figure()
        if plotGT:
            for GT in self.gateways:
                scat1 = plt.scatter(GT.gridLocationX, GT.gridLocationY, marker='x', c='r', s=28, linewidth=1.5,
                                    label=GT.name)
                # if GT.linkedSat[0] is not None:
                # scat1 = plt.scatter(GT.gridLocationX, GT.gridLocationY, marker='x', c='r', s=8, linewidth=0.5)
                # gridSatX = int((0.5 + math.degrees(GT.linkedSat[1].longitude) / 360) * GT.totalX)
                # gridSatY = int((0.5 - math.degrees(GT.linkedSat[1].latitude) / 180) * GT.totalY)
                # scat2 = plt.scatter(gridSatX, gridSatY, marker='o', s=8, linewidth=0.5, color='r')
                # print(GT.linkedSat[1])
                # print(GT)

            colors = matplotlib.cm.rainbow(np.linspace(0, 1, len(self.LEO)))

        if plotSat:
            for plane, c in zip(self.LEO, colors):
                # print('------------------------------------------------------------')
                # print('Plane: ' + str(plane.ID))
                for sat in plane.sats:
                    gridSatX = int((0.5 + math.degrees(sat.longitude) / 360) * 1440)
                    gridSatY = int((0.5 - math.degrees(sat.latitude) / 180) * 720)  # GT.totalY)
                    scat2 = plt.scatter(gridSatX, gridSatY, marker='o', s=18, linewidth=0.5, color=c, label=sat.ID)
                    # print('Longitude: ' + str(math.degrees(sat.longitude)) +  ', Grid X: ' + str(gridSatX) + '\nLatitude: ' + str(math.degrees(sat.latitude)) + ', Grid Y: ' + str(gridSatY))
                    # Longitude +-180º, latitude +-90º

        # Print path if given
        if path:
            # print('Plotting path between ' + path[0][0] + ' and ' + path[len(path)-1][0])
            if bottleneck:
                xValues = [[], [], []]
                yValues = [[], [], []]
                # bottleneck[1][-1] = 1 # used to test all links to ensure code is correct in plotting path and weakest link
                minimum = np.amin(bottleneck[1])
                length = len(path)
                index = 0
                arr = 0
                minFound = False

                while index < length:
                    xValues[arr].append(int((0.5 + path[index][1] / 360) * 1440))  # longitude
                    yValues[arr].append(int((0.5 - path[index][2] / 180) * 720))  # latitude
                    if not minFound:
                        if bottleneck[1][index] == minimum:
                            arr += 1
                            xValues[arr].append(int((0.5 + path[index][1] / 360) * 1440))  # longitude
                            yValues[arr].append(int((0.5 - path[index][2] / 180) * 720))  # latitude
                            xValues[arr].append(int((0.5 + path[index + 1][1] / 360) * 1440))  # longitude
                            yValues[arr].append(int((0.5 - path[index + 1][2] / 180) * 720))  # latitude
                            arr += 1
                            minFound = True
                    index += 1

                scat3 = plt.plot(xValues[0], yValues[0], 'b')
                scat3 = plt.plot(xValues[1], yValues[1], 'r')
                scat3 = plt.plot(xValues[2], yValues[2], 'b')
            else:
                xValues = []
                yValues = []
                for hop in path:
                    xValues.append(int((0.5 + hop[1] / 360) * 1440))  # longitude
                    yValues.append(int((0.5 - hop[2] / 180) * 720))  # latitude
                scat3 = plt.plot(xValues, yValues)  # , marker='.', c='b', linewidth=0.5, label = hop[0])

            # plt.legend([scat1, scat2, scat3], ['Ground Terminals', 'Satellites', 'Path'], loc=3, prop={'size': 7})

        if plotSat and plotGT:
            plt.legend([scat1, scat2], ['Concentrators', 'Satellites'], loc=3, prop={'size': 7})
        elif plotSat:
            plt.legend([scat2], ['Satellites'], loc=3, prop={'size': 7})
        elif plotGT:
            plt.legend([scat1], ['Concentrators'], loc=3, prop={'size': 7})

        plt.xticks([])
        plt.yticks([])

        plt.imshow(np.log10(np.array(self.getCellUsers()).transpose() + 1), )
        # plt.title('LEO constellation and Ground Terminals')
        # plt.rcParams['figure.figsize'] = 36, 12  # adjust if figure is too big or small for screen
        # plt.colorbar(fraction=0.1)  # adjust fraction to change size of color bar
        # plt.show()

    def plot3D(self):
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')

        xs = []
        ys = []
        zs = []
        xG = []
        yG = []
        zG = []
        for con in self.LEO:
            for sat in con.sats:
                xs.append(sat.x)
                ys.append(sat.y)
                zs.append(sat.z)
        ax.scatter(xs, ys, zs, marker='o')
        for GT in self.gateways:
            xG.append(GT.x)
            yG.append(GT.y)
            zG.append(GT.z)
        ax.scatter(xG, yG, zG, marker='^')
        plt.show()


def plot2D_plotly_starlink(earth):
    import plotly.graph_objects as go
    sat_lons = []
    sat_lats = []
    sat_id_list = []
    hover_texts = []

    # 卫星经纬度
    for plane in earth.LEO:
        for sat in plane.sats:
            lon = float(sat.longitude) * 180 / 3.1415926
            lat = float(sat.latitude) * 180 / 3.1415926
            sat_lons.append(lon)
            sat_lats.append(lat)
            sat_id_list.append(sat.ID)
            hover_texts.append(f"ID: {sat.ID}<br>Lon: {lon:.2f}°<br>Lat: {lat:.2f}°")

    # 绘制卫星点
    sat_trace = go.Scattergeo(
        lon=sat_lons,
        lat=sat_lats,
        mode='markers',
        marker=dict(size=6, color='blue'),
        text=hover_texts,
        hoverinfo='text',
        name='Satellites'
    )

    # 辅助线：经度0°、180°、±90°，纬度±55°
    lines = []
    # 经度0°
    lines.append(go.Scattergeo(
        lon=[0, 0], lat=[-90, 90], mode='lines',
        line=dict(color='gray', width=2, dash='dash'),
        showlegend=False, name='Lon 0°'))
    # 经度180°
    lines.append(go.Scattergeo(
        lon=[180, 180], lat=[-90, 90], mode='lines',
        line=dict(color='gray', width=2, dash='dash'),
        showlegend=False, name='Lon 180°'))
    # 经度-90°
    lines.append(go.Scattergeo(
        lon=[-90, -90], lat=[-90, 90], mode='lines',
        line=dict(color='gray', width=2, dash='dash'),
        showlegend=False, name='Lon -90°'))
    # 经度+90°
    lines.append(go.Scattergeo(
        lon=[90, 90], lat=[-90, 90], mode='lines',
        line=dict(color='gray', width=2, dash='dash'),
        showlegend=False, name='Lon 90°'))
    # 纬度+55°
    lines.append(go.Scattergeo(
        lon=[-180, 180], lat=[55, 55], mode='lines',
        line=dict(color='gray', width=2, dash='dash'),
        showlegend=False, name='Lat 55°'))
    # 纬度-55°
    lines.append(go.Scattergeo(
        lon=[-180, 180], lat=[-55, -55], mode='lines',
        line=dict(color='gray', width=2, dash='dash'),
        showlegend=False, name='Lat -55°'))

    fig = go.Figure(data=[sat_trace] + lines)
    fig.update_layout(
        title='Starlink 2D Topology',
        geo=dict(
            projection_type='equirectangular',
            showland=True,
            landcolor='rgb(243, 243, 243)',
            showcountries=True,
            lataxis=dict(range=[-90, 90]),
            lonaxis=dict(range=[-180, 180]),
        ),
        margin=dict(l=0, r=0, t=40, b=0)
    )
    fig.show()
    return fig


def plot3D_plotly_area_buttons(earth, G, areas):
    xs, ys, zs = [], [], []
    sat_id_list = []
    area_id_list = []
    sat_area_map = {}
    hover_texts = []
    sat_lon = []
    sat_lat = []

    # 1. 生成卫星坐标、区域映射、经纬度、hover信息
    for area_id, area in areas.items():
        for sat in area.sat_list:
            xs.append(sat.x / 1e6)
            ys.append(sat.y / 1e6)
            zs.append(sat.z / 1e6)
            sat_id_list.append(sat.ID)
            area_id_list.append(area_id)
            sat_area_map[sat.ID] = area_id
            # 卫星经纬度（转为度）
            sat_lon.append(round(float(sat.longitude) * 180 / 3.1415926, 2))
            sat_lat.append(round(float(sat.latitude) * 180 / 3.1415926, 2))

    for idx, sat_id in enumerate(sat_id_list):
        neighbors = [v for u, v in G.edges(sat_id) if v in sat_id_list]
        neighbors += [u for u, v in G.edges() if v == sat_id and u in sat_id_list]
        neighbors = list(set(neighbors))
        neighbor_str = "<br>".join(str(n) for n in neighbors)
        area_str = str(sat_area_map.get(sat_id, "未知"))
        lon = sat_lon[idx]
        lat = sat_lat[idx]
        hover_text = (
            f"卫星编号: {sat_id}<br>"
            f"所属区域: {area_str}<br>"
            f"经度: {lon}°<br>"
            f"纬度: {lat}°<br>"
            f"ISL连接: <br>{neighbor_str if neighbor_str else '无'}"
        )
        hover_texts.append(hover_text)

    # 2. 生成链路数据
    edge_x_in, edge_y_in, edge_z_in = [], [], []
    edge_x_out, edge_y_out, edge_z_out = [], [], []
    for u, v in G.edges():
        if 'sat' in G.nodes[u] and 'sat' in G.nodes[v]:
            sat1 = G.nodes[u]['sat']
            sat2 = G.nodes[v]['sat']
            area1 = sat_area_map.get(sat1.ID, None)
            area2 = sat_area_map.get(sat2.ID, None)
            if area1 == area2:
                edge_x_in += [sat1.x / 1e6, sat2.x / 1e6, None]
                edge_y_in += [sat1.y / 1e6, sat2.y / 1e6, None]
                edge_z_in += [sat1.z / 1e6, sat2.z / 1e6, None]
            else:
                edge_x_out += [sat1.x / 1e6, sat2.x / 1e6, None]
                edge_y_out += [sat1.y / 1e6, sat2.y / 1e6, None]
                edge_z_out += [sat1.z / 1e6, sat2.z / 1e6, None]

    # 3. 生成所有帧（每个Area一个帧+初始帧）
    frames = []
    buttons = []

    # 初始帧：所有卫星蓝色，不显示链路
    init_colors = ['blue'] * len(sat_id_list)
    frames.append(go.Frame(
        data=[
            go.Scatter3d(
                x=xs, y=ys, z=zs,
                mode='markers',
                marker=dict(size=4, color=init_colors),
                name='Satellites',
                hoverinfo='text',
                text=hover_texts
            ),
            go.Scatter3d(x=[], y=[], z=[], mode='lines', line=dict(color='yellow', width=5), name='区域内ISL'),
            go.Scatter3d(x=[], y=[], z=[], mode='lines', line=dict(color='red', width=5), name='区域间ISL')
        ],
        name="all"
    ))

    # 每个Area一个帧
    for area_id in areas.keys():
        area_colors = []
        for i, sat_id in enumerate(sat_id_list):
            if sat_area_map[sat_id] == area_id:
                area_colors.append('red')
            else:
                area_colors.append('blue')
        frames.append(go.Frame(
            data=[
                go.Scatter3d(
                    x=xs, y=ys, z=zs,
                    mode='markers',
                    marker=dict(size=4, color=area_colors),
                    name='Satellites',
                    hoverinfo='text',
                    text=hover_texts
                ),
                go.Scatter3d(
                    x=edge_x_in, y=edge_y_in, z=edge_z_in,
                    mode='lines',
                    line=dict(color='yellow', width=5),
                    name='区域内ISL'
                ),
                go.Scatter3d(
                    x=edge_x_out, y=edge_y_out, z=edge_z_out,
                    mode='lines',
                    line=dict(color='red', width=5),
                    name='区域间ISL'
                )
            ],
            name=str(area_id)
        ))
        buttons.append(dict(
            label=f"高亮区域 {area_id}",
            method="animate",
            args=[[str(area_id)], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]
        ))

    # 添加"全部"按钮
    buttons.insert(0, dict(
        label="全部",
        method="animate",
        args=[["all"], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]
    ))

    # 4. 初始图
    fig = go.Figure(
        data=frames[0].data,
        layout=go.Layout(
            updatemenus=[{
                "type": "buttons",
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 1.05,
                "y": 0.8
            }],
            scene=dict(
                xaxis_title='X (1000 km)',
                yaxis_title='Y (1000 km)',
                zaxis_title='Z (1000 km)'
            ),
            showlegend=True,
            title="Starlink 3D Topology (区域高亮/链路分色/交互按钮/经纬度信息)"
        ),
        frames=frames
    )
    return fig


###############################################################################
###############################    分层    ###############################
###############################################################################
def build_area_graph(areas, global_graph):
    # 构建区域间图
    area_g = nx.Graph()
    # 先将Areas作为点集合加入图中
    for area in areas:
        area_g.add_node(area.area_id, area=area)
    # 处理链路间关系（取所有链接的平均值）
    for area1, area2 in itertools.combinations(areas, 2):
        # 用字典存储每个属性的所有值
        attr_lists = {
            'slant_range': [],
            'dataRate': [],
            'dataRateOG': [],
            'hop': [],
            'latency': []
        }
        # 不重复遍历区域
        for sat in area1.boundary_sats:
            neighbors = list(nx.neighbors(global_graph, sat.ID))
            for nid in neighbors:
                # 剥离网关因为网关uid里面没有'sat'属性对应的sat对象
                neighbor_sat1 = [global_graph.nodes[nid]['sat'] for nid in neighbors if
                                 'sat' in global_graph.nodes[nid]]
                # 遍历区域A的所有情况
                for neighbor_sat in neighbor_sat1:
                    if neighbor_sat.in_Area == area2.area_id:  # 如果邻居处于Area2当中则
                        edge_attrs = global_graph[sat.ID][nid]  # 取出所有边属性
                        for key in attr_lists:
                            if key in edge_attrs:
                                attr_lists[key].append(edge_attrs[key])
        # 只俩区域间有链路 则计算平均
        if len(attr_lists['slant_range']) > 0:
            avg_attrs = {key: (sum(vals) / len(vals) if vals else None) for key, vals in attr_lists.items()}
            area_g.add_edge(area1.area_id, area2.area_id, **avg_attrs, link_count=len(attr_lists['slant_range']))

    return area_g


# 创建分层路由算法，现在要求输入网关到网关的路径可以进行寻路，
# 如果拓扑更新后则也可以根据当前卫星位置到目的地进行寻路 拓扑更新查看方法 
# # Simpy process for handling moving the constellation and the satellites within the constellation
# self.moveConstellation = env.process(self.moveConstellation(env, deltaT, getRates))

# ========================================
# 旧函数（已被 select_exit_satellite_with_load_balance 替代）
# 保留作为备份，如需回滚可取消注释
# ========================================
# def select_exit_satellite_improved(areaA, areaB, global_graph, LOAD_THRESHOLD):
#     """
#     改进的出入口卫星选择函数，不使用缓存，每次都重新计算
#     """
#     any_connection = False
#     for exit_sat in areaA.boundary_sats:
#         for entry_sat in areaB.boundary_sats:
#             if global_graph.has_edge(exit_sat.ID, entry_sat.ID):
#                 any_connection = True
#                 break
#         if any_connection:
#             break
#     if not any_connection:
#         print(f"DEBUG: 区域 {areaA.area_id} 到 {areaB.area_id} 确实没有直接ISL连接")
#         print(f"DEBUG: 区域A边界卫星数: {len(areaA.boundary_sats)}, 区域B边界卫星数: {len(areaB.boundary_sats)}")
#         return -1
#     # 原有逻辑
#     pairs = []
#     for exit_sat in areaA.boundary_sats:
#         for entry_sat in areaB.boundary_sats:
#             if global_graph.has_edge(exit_sat.ID, entry_sat.ID):
#                 exit_load = exit_sat.queue_length
#                 entry_load = entry_sat.queue_length
#                 pairs.append((exit_sat, entry_sat, exit_load, entry_load))
# 
#     # 按 max(出口负载, 入口负载) 从小到大排序，直接选择负载最优的
#     pairs.sort(key=lambda x: (max(x[2], x[3]), x[2] + x[3], x[0].ID, x[1].ID))
#     
#     if pairs:
#         # 直接选择负载最优的卫星对，不使用阈值限制
#         best_pair = pairs[0]  # 排序后第一个就是最优的
#         print(f"DEBUG: 选择负载最优卫星对，负载: 出口={best_pair[2]}, 入口={best_pair[3]}")
#         # 返回格式保持一致：[(exit_sat, entry_sat)]
#         result = [(best_pair[0], best_pair[1])]
#         return result
#     else:
#         return -1


# ========================================
# 负载均衡函数 - Version 1.3 动态归一化
# ========================================
def calculate_link_capacity(exit_sat, entry_sat, global_graph, max_dataRate, load_threshold=500):
    """
    计算出入口卫星对的可用容量分数（使用归一化速率）
  
    参数：
        exit_sat: 出口卫星对象
        entry_sat: 入口卫星对象
        global_graph: 全局图
        max_dataRate: 当前所有候选卫星对中的最大速率（用于归一化）
        load_threshold: 负载阈值（默认500，对应全局LOAD_layer）
  
    返回：
        float: 可用容量分数 [0, 1.0]
    """
    # 获取链路传输速率
    if global_graph.has_edge(exit_sat.ID, entry_sat.ID):
        dataRate = global_graph[exit_sat.ID][entry_sat.ID].get('dataRate', 1.0)
    else:
        return 0.0  # 无连接，容量为0
  
    # 计算负载
    exit_load = exit_sat.queue_length
    entry_load = entry_sat.queue_length
    total_load = exit_load + entry_load
  
    # 计算负载因子（归一化到[0,1]）
    load_factor = min(total_load / (2 * load_threshold), 1.0)
  
    # 归一化速率（相对于候选中的最大速率）
    dataRate_normalized = dataRate / max_dataRate if max_dataRate > 0 else 0
  
    # 计算可用容量（使用显式权重，归一化后）
    alpha = 0.6  # 速率权重
    beta = 0.4   # 负载权重
    available_capacity = alpha * dataRate_normalized + beta * (1 - load_factor)
  
    return available_capacity

def select_multiple_exit_satellites(areaA, areaB, global_graph, load_threshold=500):
    """
    获取区域间所有可用的出入口卫星对及其容量（使用动态归一化）
  
    参数：
        areaA: 源区域对象
        areaB: 目标区域对象
        global_graph: 全局图
        load_threshold: 负载阈值（默认500，对应全局LOAD_layer）
  
    返回：
        List[tuple]: [(exit_sat, entry_sat, capacity), ...]
        如果无可用连接，返回空列表
    """
    # 第一步：找到所有候选并获取最大速率
    candidates_info = []  # 存储 (exit_sat, entry_sat, dataRate)
    max_dataRate = 0
  
    for exit_sat in areaA.boundary_sats:
        for entry_sat in areaB.boundary_sats:
            if global_graph.has_edge(exit_sat.ID, entry_sat.ID):
                dataRate = global_graph[exit_sat.ID][entry_sat.ID].get('dataRate', 1.0)
                candidates_info.append((exit_sat, entry_sat, dataRate))
                max_dataRate = max(max_dataRate, dataRate)
  
    if not candidates_info or max_dataRate == 0:
        return []  # 无可用连接
  
    # 第二步：使用最大速率归一化，计算容量
    candidates = []
    for exit_sat, entry_sat, dataRate in candidates_info:
        capacity = calculate_link_capacity(
            exit_sat, entry_sat, global_graph, max_dataRate, load_threshold
        )
        candidates.append((exit_sat, entry_sat, capacity))
  
    # 按容量排序（从大到小）
    candidates.sort(key=lambda x: x[2], reverse=True)
  
    return candidates

def select_exit_satellite_with_load_balance(areaA, areaB, global_graph, load_threshold=500):
    """
    从多个出入口卫星对中按容量加权随机选择
    参数：
        areaA: 源区域对象
        areaB: 目标区域对象
        global_graph: 全局图
        load_threshold: 负载阈值（默认500，对应全局LOAD_layer）
    返回：
        tuple: (exit_sat, entry_sat) 或 -1（无可用连接）
    """
    # 获取所有候选卫星对
    candidates = select_multiple_exit_satellites(areaA, areaB, global_graph, load_threshold)
  
    if not candidates:
        print(f"DEBUG: 区域 {areaA.area_id} 到 {areaB.area_id} 没有可用的ISL连接")
        return -1
  
    # 情况1：只有1个候选，直接返回
    if len(candidates) == 1:
        return (candidates[0][0], candidates[0][1])
  
    # 情况2：有多个候选，按容量概率选择
    # 过滤出容量>0的候选
    valid_candidates = [(e, n, c) for e, n, c in candidates if c > 0]
  
    if not valid_candidates:
        # 所有卫星对都过载，选择速率最大的（兜底策略）
        print(f"⚠️ 警告：区域 {areaA.area_id} 到 {areaB.area_id} 所有通道过载，选择速率最大的")
        best = max(candidates, key=lambda x: global_graph[x[0].ID][x[1].ID].get('dataRate', 0))
        return (best[0], best[1])
  
    # 提取卫星对和容量
    sat_pairs = [(e, n) for e, n, c in valid_candidates]
    capacities = [c for e, n, c in valid_candidates]
  
    # 按容量加权随机选择
    selected_pair = random.choices(sat_pairs, weights=capacities, k=1)[0]
  
    return selected_pair


def select_intra_area_path(area, src, dst, get_edge_load, LOAD_THRESHOLD, global_graph, earth):
    """
    在预先存好的K条路径中选择满足负载要求的路径
    """
    if src not in area.intra_routing_table:
        print(f"[ERROR] 路由表中没有src: {src}对应区域为{get_sat_area(src, earth)}，当前区域是{area.area_id}")
        return None
    if dst not in area.intra_routing_table[src]:
        print(f"[ERROR] 路由表中没有dst : {dst}对应区域为{get_sat_area(dst, earth)}，当前区域是{area.area_id}")
        return None

    paths = area.intra_routing_table[src][dst]
    if paths and not isinstance(paths[0], list):
        paths = [paths]

    if not paths:
        print(f"[ERROR]区域内路径本来就为空{src}到{dst}")
        return None

    best_path = None
    min_max_load = float('inf')  # 记录最小的最大负载

    # 遍历所有路径
    for path in paths:
        # 记录路由上每一跳卫星的负载数据包
        loads = [get_edge_load(global_graph, v) for v in path[1:]]
        max_load = max(loads)

        # 选择满足最大负载前提下最小负载数据包的路径
        if max_load <= LOAD_THRESHOLD and max_load < min_max_load:
            best_path = path
            min_max_load = max_load

    if best_path is not None:
        return best_path
    else:
        # 如果找不到满足负载要求的路径，采用多级回退策略
        # 回退1: 选择负载最小的预计算路径
        if paths:
            min_load_path = min(paths, key=lambda p: max([get_edge_load(global_graph, v) for v in p[1:]]))
            print(f"DEBUG: 选择负载最小的预计算路径，最大负载: {max([get_edge_load(global_graph, v) for v in min_load_path[1:]])}")
            return min_load_path
        
        # 回退2: 尝试用不同权重重新计算最短路径
        try:
            # 先尝试用invDataRate
            return nx.shortest_path(area.graph, src, dst, weight='invDataRate')
        except:
            try:
                # 最后尝试不用权重（跳数最少）
                return nx.shortest_path(area.graph, src, dst)
            except:
                print(f"ERROR: 无法找到任何路径 {src}到{dst}，可能图不连通")
                return None


def layer_routing(earth, global_graph, current_node, destination_gateway, LOAD_THRESHOLD=LOAD_layer):
    """
    计算current_node到destination_gateway的分层路由路径。
    current_node: 可以是卫星对象或网关对象
    destination_gateway: 目的地网关对象
    - 每一跳都在当前区域找到出口卫星，在下一区域找到入口卫星
    - 区域间链路拼接为出口卫星到下一区域入口卫星
    - 区域内路径为入口到出口
    - 最后一跳为目标区域入口到目标卫星
    """
    # 初始化路径为空
    full_path = []
    # 判断current_node类型
    if hasattr(current_node, 'linkedSat'):
        # 网关对象
        src_area = current_node.linkedSat[1].in_Area
        src_sat = current_node.linkedSat[1]
        start_name = current_node.name
        start_lon = current_node.longitude
        start_lat = current_node.latitude
        dst_area = destination_gateway.linkedSat[1].in_Area
        dst_sat = destination_gateway.linkedSat[1]
        # 起点和终点相同
        if current_node == destination_gateway:
            raise ValueError("起点和终点相同")
        if src_sat is None or dst_sat is None:
            raise ValueError("起点或终点为空")
        # 网关的信息加入到路径中
        full_path.append([start_name, start_lon, start_lat])

        # 区域内如需修改则改 select_intra_area_path 函数
        if src_area == dst_area and src_sat.ID != dst_sat.ID:

            area = earth.Areas[src_area]
            selected_path = select_intra_area_path(area, src_sat.ID, dst_sat.ID, get_edge_load, LOAD_THRESHOLD,
                                                   global_graph, earth)
            if selected_path is None:
                reason = f"区域内路由的错误select_intra_area_path：在卫星{src_sat.ID}和卫星{dst_sat.ID}之间不存在路径"
                return -1
            # 区域内路径的卫星信息加入到路径中
            for sat_id in selected_path:
                sat = global_graph.nodes[sat_id]['sat']
                full_path.append([sat.ID, math.degrees(sat.longitude), math.degrees(sat.latitude)])
            full_path.append([destination_gateway.name, destination_gateway.longitude, destination_gateway.latitude])
            return full_path
        if src_area != dst_area and src_sat.ID != dst_sat.ID:
            # 新增：收集所有可行路径及其最大负载
            all_valid_paths = []
            area_paths = earth.Areas[src_area].inter_routing_table[src_area][dst_area]
            if not area_paths:
                reason = f"区域间的路由表寻找不到卫星{src_sat.ID}和卫星{dst_sat.ID}之间的区域间路径"
                return -1
            for path in area_paths:
                current_sat = src_sat
                temp_path = []
                path_failed = False
                path_sat_ids = []
                for i in range(len(path) - 1):
                    areaA_id = path[i]
                    areaB_id = path[i + 1]
                    areaA = earth.Areas[areaA_id]
                    areaB = earth.Areas[areaB_id]
                    if current_sat.in_Area != areaA_id:
                        print(
                            f"警告：current_sat {current_sat.ID} 在区域 {current_sat.in_Area}，但当前处理的是区域 {areaA_id}")
                        path_failed = True
                        break
                    result = select_exit_satellite_with_load_balance(areaA, areaB, global_graph, LOAD_THRESHOLD)
                    if result == -1:
                        print(f"区域间的出入口卫星对为空{areaA_id}到{areaB_id}")
                        path_failed = True
                        break
                    exit_sat, entry_sat = result
                    if current_sat.ID != exit_sat.ID:
                        area_path = select_intra_area_path(areaA, current_sat.ID, exit_sat.ID, get_edge_load,
                                                           LOAD_THRESHOLD, global_graph, earth)
                        if area_path is None:
                            print(f"区域内的路径为空{exit_sat.ID}到{entry_sat.ID}")
                            path_failed = True
                            break
                        for sat_id in area_path:
                            sat = global_graph.nodes[sat_id]['sat']
                            temp_path.append([sat.ID, math.degrees(sat.longitude), math.degrees(sat.latitude)])
                            path_sat_ids.append(sat.ID)
                    if current_sat.ID == exit_sat.ID:
                        temp_path.append([current_sat.ID, current_sat.longitude, current_sat.latitude])
                        path_sat_ids.append(current_sat.ID)
                    current_sat = entry_sat
                # 最后一段区域内拼接
                if not path_failed:
                    if current_sat.ID == dst_sat.ID:
                        temp_path.append([current_sat.ID, current_sat.longitude, current_sat.latitude])
                        path_sat_ids.append(current_sat.ID)
                        temp_path.append([destination_gateway.name, math.degrees(destination_gateway.longitude),
                                          math.degrees(destination_gateway.latitude)])
                    else:
                        area_path = select_intra_area_path(areaB, current_sat.ID, dst_sat.ID, get_edge_load,
                                                           LOAD_THRESHOLD, global_graph, earth)
                        if area_path is None:
                            continue
                        for sat_id in area_path:
                            sat = global_graph.nodes[sat_id]['sat']
                            temp_path.append([sat.ID, math.degrees(sat.longitude), math.degrees(sat.latitude)])
                            path_sat_ids.append(sat.ID)
                        temp_path.append([destination_gateway.name, math.degrees(destination_gateway.longitude),
                                          math.degrees(destination_gateway.latitude)])
                    # 统计最大队列负载
                    if path_sat_ids:
                        max_queue = max(global_graph.nodes[sid]['sat'].queue_length for sid in path_sat_ids)
                    else:
                        max_queue = float('inf')
                    all_valid_paths.append((list(temp_path), max_queue))
            # 循环外统一选最优路径
            if all_valid_paths:
                best_path, min_max_queue = min(all_valid_paths, key=lambda x: x[1])
                return best_path
            else:
                print(f"区域间的路径为空{src_sat.ID}到{dst_sat.ID}")
                return -1

    elif hasattr(current_node, 'in_Area'):
        # 如果当前卫星是目的地网关的链接卫星则直接返回full_path

        # 卫星对象
        src_area = current_node.in_Area
        src_sat = current_node
        start_name = current_node.ID
        start_lon = current_node.longitude
        start_lat = current_node.latitude
        dst_area = destination_gateway.linkedSat[1].in_Area
        dst_sat = destination_gateway.linkedSat[1]
        # 起点和终点相同
        if current_node == destination_gateway:
            raise ValueError("起点和终点相同")
        if src_sat is None or dst_sat is None:
            raise ValueError("起点或终点为空")

        full_path = []
        # 如果直接链接则直接full_path
        if current_node.ID == destination_gateway.linkedSat[1].ID:
            full_path.append([current_node.ID, current_node.longitude, current_node.latitude])
            full_path.append([destination_gateway.name, destination_gateway.longitude, destination_gateway.latitude])
            return full_path

        else:
            # 区域内如需修改则改 select_intra_area_path 函数
            if src_area == dst_area and src_sat.ID != dst_sat.ID:
                area = earth.Areas[src_area]
                selected_path = select_intra_area_path(area, src_sat.ID, dst_sat.ID, get_edge_load, LOAD_THRESHOLD,
                                                       global_graph, earth)
                if selected_path is None:
                    print(f"1区域内路径为空{src_sat.ID}到{dst_sat.ID}")
                    return -1
                # 区域内路径的卫星信息加入到路径中
                for sat_id in selected_path:
                    sat = global_graph.nodes[sat_id]['sat']
                    full_path.append([sat.ID, math.degrees(sat.longitude), math.degrees(sat.latitude)])
                full_path.append(
                    [destination_gateway.name, destination_gateway.longitude, destination_gateway.latitude])
                return full_path
            if src_area != dst_area and src_sat.ID != dst_sat.ID:
                # 新增：收集所有可行路径及其最大负载
                all_valid_paths = []
                area_paths = earth.Areas[src_area].inter_routing_table[src_area][dst_area]
                if not area_paths:
                    reason = f"3469区域间的路由表寻找不到卫星{src_sat.ID}和卫星{dst_sat.ID}之间的区域间路径"
                    return -1
                for path in area_paths:
                    current_sat = src_sat
                    temp_path = []
                    path_failed = False
                    path_sat_ids = []
                    for i in range(len(path) - 1):
                        areaA_id = path[i]
                        areaB_id = path[i + 1]
                        areaA = earth.Areas[areaA_id]
                        areaB = earth.Areas[areaB_id]
                        if current_sat.in_Area != areaA_id:
                            print(
                                f"警告：current_sat {current_sat.ID} 在区域 {current_sat.in_Area}，但当前处理的是区域 {areaA_id}")
                            path_failed = True
                            break
                        result = select_exit_satellite_with_load_balance(areaA, areaB, global_graph, LOAD_THRESHOLD)
                        if result == -1:
                            print(f"区域间的出入口卫星对为空{areaA_id}到{areaB_id}")
                            path_failed = True
                            break
                        exit_sat, entry_sat = result
                        if current_sat.ID != exit_sat.ID:
                            area_path = select_intra_area_path(areaA, current_sat.ID, exit_sat.ID, get_edge_load,
                                                               LOAD_THRESHOLD, global_graph, earth)
                            if area_path is None:
                                print(f"区域内的路径为空{exit_sat.ID}到{entry_sat.ID}")
                                path_failed = True
                                break
                            for sat_id in area_path:
                                sat = global_graph.nodes[sat_id]['sat']
                                temp_path.append([sat.ID, math.degrees(sat.longitude), math.degrees(sat.latitude)])
                                path_sat_ids.append(sat.ID)
                        if current_sat.ID == exit_sat.ID:
                            temp_path.append([current_sat.ID, current_sat.longitude, current_sat.latitude])
                            path_sat_ids.append(current_sat.ID)
                        current_sat = entry_sat
                    # 最后一段区域内拼接
                    if not path_failed:
                        if current_sat.ID == dst_sat.ID:
                            temp_path.append([current_sat.ID, current_sat.longitude, current_sat.latitude])
                            path_sat_ids.append(current_sat.ID)
                            temp_path.append([destination_gateway.name, math.degrees(destination_gateway.longitude),
                                              math.degrees(destination_gateway.latitude)])
                        else:
                            area_path = select_intra_area_path(areaB, current_sat.ID, dst_sat.ID, get_edge_load,
                                                               LOAD_THRESHOLD, global_graph, earth)
                            if area_path is None:
                                continue
                            for sat_id in area_path:
                                sat = global_graph.nodes[sat_id]['sat']
                                temp_path.append([sat.ID, math.degrees(sat.longitude), math.degrees(sat.latitude)])
                                path_sat_ids.append(sat.ID)
                            temp_path.append([destination_gateway.name, math.degrees(destination_gateway.longitude),
                                              math.degrees(destination_gateway.latitude)])
                        # 统计最大队列负载
                        if path_sat_ids:
                            max_queue = max(global_graph.nodes[sid]['sat'].queue_length for sid in path_sat_ids)
                        else:
                            max_queue = float('inf')
                        all_valid_paths.append((list(temp_path), max_queue))
                # 循环外统一选最优路径
                if all_valid_paths:
                    best_path, min_max_queue = min(all_valid_paths, key=lambda x: x[1])
                    return best_path
                else:
                    print(f"区域间的路径为空{src_sat.ID}到{dst_sat.ID}")
                    return -1
            else:
                print(f"youqingk")
    else:
        raise ValueError("current_node类型错误，必须为网关或卫星对象")


def select_exit_satellite(areaA, areaB, global_graph, LOAD_THRESHOLD):
    """
    选择区域间的出入口卫星对，优先考虑负载均衡
    """
    pairs = []
    for exit_sat in areaA.boundary_sats:
        for entry_sat in areaB.boundary_sats:
            if global_graph.has_edge(exit_sat.ID, entry_sat.ID):
                exit_load = exit_sat.queue_length
                entry_load = entry_sat.queue_length
                edge_data = global_graph[exit_sat.ID][entry_sat.ID]
                dataRate = edge_data.get('dataRate', 1)
                # 计算综合评分 (负载越小越好)
                score = max(exit_load, entry_load)
                pairs.append((exit_sat, entry_sat, exit_load, entry_load, score))

    # 按综合评分从小到大排序，直接选择负载最优的
    pairs.sort(key=lambda x: x[4])

    if pairs:
        # 直接选择负载最优的卫星对，不使用阈值限制
        best_pair = pairs[0]  # 排序后第一个就是最优的
        print(f"DEBUG: 选择负载最优卫星对，负载: 出口={best_pair[2]}, 入口={best_pair[3]}")
        # 返回格式保持一致：[(exit_sat, entry_sat)]
        result = [(best_pair[0], best_pair[1])]
        return result
    else:
        return -1


# 造一个输入卫星编号输出卫星区域的函数
def get_sat_area(sat_id, earth):
    for area in earth.Areas:
        if sat_id in area.graph.nodes:
            return area.area_id
    return None


def get_edge_load(graph, v):
    # v是下一跳卫星ID
    return graph.nodes[v]['sat'].queue_length


def fast_diverse_paths(G, source, target, k=3, weight='dataRate', penalty=1):
    """
    使用Dijkstra算法的变体快速计算多条差异化路径
    """
    # 首先检查节点是否存在
    if source not in G:
        print(f"警告: 源节点 {source} 不在图中")
        return []
    if target not in G:
        print(f"警告: 目标节点 {target} 不在图中")
        return []

    # 如果源和目标相同，返回单节点路径
    if source == target:
        print(f"源节点和目标节点相同: {source}")
        return [[source]]

    try:
        # 计算第一条最短路径
        path1 = nx.shortest_path(G, source, target, weight=weight)
        paths = [path1]

        if k <= 1:
            return paths

        # 临时增加原路径边的权重，以便找到差异化路径
        G_temp = G.copy()
        # 增加第一条路径边的权重
        for i in range(min(k - 1, 2)):  # 最多找2条额外路径
            # 对上一条路径的所有边增加权重
            for j in range(len(paths[-1]) - 1):
                u, v = paths[-1][j], paths[-1][j + 1]
                if G_temp.has_edge(u, v):
                    # 增加边的权重
                    old_weight = G_temp[u][v].get(weight, 1)
                    G_temp[u][v][weight] = old_weight * penalty

            try:
                # 使用修改后的权重找新路径
                new_path = nx.shortest_path(G_temp, source, target, weight=weight)
                if new_path not in paths:
                    paths.append(new_path)
            except nx.NetworkXNoPath:
                break

        return paths
    except (nx.NetworkXNoPath, nx.NetworkXError):
        return []


def initialize(env, popMapLocation, GTLocation, distance, inputParams, movementTime, totalLocations):
    """
    Initializes an instance of the earth with cells from a population map and gateways from a csv file.
    During initialisation, several steps are performed to prepare for simulation:
        - GTs find the cells that within their ground coverage areas and "link" to them.
        - A certain LEO Constellation with a given architecture is created.
        - Satellites are distributed out to GTs so each GT connects to one satellite (if possible) and each satellite
        only has one connected GT.
        - A graph is created from all the GSLs and ISLs
        - Paths are created from each GT to all other GTs
        - Buffers and processes are created on all GTs and satellites used for sending the blocks throughout the network
    """
    pathing = K
    print("pathing 算法为：", pathing)
    constellationType = inputParams['Constellation'][0]
    fraction = inputParams['Fraction'][0]
    testType = inputParams['Test type'][0]

    if testType == "Rates":
        getRates = True
    else:
        getRates = False

    # Load earth and gateways
    earth = Earth(env, popMapLocation, GTLocation, constellationType, inputParams, movementTime, totalLocations,
                  getRates)
    print(earth)
    print()

    earth.linkCells2GTs(distance)
    earth.linkSats2GTs("Optimize")

    # 假设 earth1 是你的 Earth 实例
    for plane in earth.LEO:
        for sat in plane.sats:
            if sat.linkedGT is not None:
                sat.max_queue_length = 20000000  # 网关直连卫星
            else:
                sat.max_queue_length = LOAD_THRESHOLD  # 其他卫星

    # 打造基于最短路径的图
    graph = createGraph(earth)
    random.seed(42)
    #graph = degrade_random_satellite_links(graph, num_satellites=400, degrade_factor=0.2)
    earth.graph = graph

    if pathing == "分层算法":
        areas = {}
        # 分区域方法：经纬度划分18个区域
        for area_id in range(18):
            area = Area(area_id)
            area.assign_areas_to_sats1(earth)
            areas[area_id] = area
            earth.Areas.append(area)

        # 以上完成了区域的划分和对Area进行卫星对象的添加
        areas
        # 将卫星纳入划分出的区域Area 通过卫星的属性in_Area 来返回所在区域ID
        a = []
        for area in earth.Areas:
            area.create_area_graph(earth, graph)  # 创建区域内的图 TODO
            # 这里检测确保每个卫星都必须在一个图中
            pass
            # 1.获取所有区域内部的边界卫星
            area.find_boundary_sats_for_area(graph)  # Todo

        # 创建区域间的图 TODO
        Area_g = build_area_graph(earth.Areas, graph)  # 创建两个区域间的图
        # 可视化starlink的2D拓扑图：
        fig1 = plot3D_plotly_area_buttons(earth, graph, areas)
        fig1.write_html("starlink_3d_area_buttons.html")
        # 可视化starlink的D拓扑图
        # fig = plot2D_plotly_starlink(earth)
        # fig.write_html("starlink_2d_topology.html")

        # 接下来需要计算区域内的路由表。全是卫星到卫星的路径
        no_graph_areas = []
        for area in earth.Areas:
            if area.graph is None:
                no_graph_areas.append(area.area_id)
                continue
            for src in area.graph.nodes:
                area.intra_routing_table[src] = {}
                for dst in area.graph.nodes:
                    if src != dst:
                        path = fast_diverse_paths(area.graph, src, dst, k=3, weight=W, penalty=1.5)
                        area.intra_routing_table[src][dst] = path
                        if area.intra_routing_table[src][dst] == []:
                            path = nx.shortest_path(graph, src, dst, weight=W)
                            area.intra_routing_table[src][dst] = path
                        # print(f"找到了{src}到{dst}的路径{path}")
                        if area.intra_routing_table[src][dst] == []:
                            print(f"区域内{area.area_id}路径由于不存在路径为空{src}到{dst}")

        # 接下来需要计算区域间的路由表区间的图：Area_g
        for area in earth.Areas:
            area.inter_routing_table[area.area_id] = {}
            # area.next_hop_table = {}
            for target_area in earth.Areas:
                if area.area_id != target_area.area_id:
                    # 以slant_range为权重计算最短路径
                    path = fast_diverse_paths(Area_g, area.area_id, target_area.area_id, k=3, weight=W, penalty=1.5)
                    area.inter_routing_table[area.area_id][target_area.area_id] = path
                    if area.inter_routing_table[area.area_id][target_area.area_id] == []:
                        print(f"22区域间路径由于不存在路径为空{area.area_id}到{target_area.area_id}")
                        # area.inter_routing_table[area.area_id][target_area.area_id] = []

    # 还有将区域Area视为一个结点所有Area的图Area_g
    for gt in earth.gateways:
        gt.graph = graph

    paths = []
    # make paths for all source destination pairs
    if pathing == "shorest":
        for GT in earth.gateways:
            for destination in earth.gateways:
                if GT != destination:
                    if destination.linkedSat[0] is not None and GT.linkedSat[0] is not None:
                        path = getShortestPath(GT.name, destination.name, earth.pathParam, GT.graph)
                        # [['Los Angeles', -118.24, 34.05], ['45_3', -119.74356460655842, 35.86580209291534], ['16_18', -115.25643539344159, 35.86580209291534], ['16_19', -126.64069643489415, 50.933087068526554], ['42_2', -123.35930356510582, 50.933087068526596], ['42_1', -102.04648580977185, 63.88921054417309], ['42_0', -59.99999999999999, 69.99999999999997], ['42_20', -17.953514190228088, 63.88921054417306], ['42_19', 3.35930356510587, 50.933087068526554], ['68_2', 6.640696434894183, 50.933087068526596], ['68_3', -4.743564606558393, 35.86580209291534], ['Malaga', -4.41, 36.72]]
                        # 这里的path是个二维数组[[],[],[]]
                        GT.paths[destination.name] = path
                        # paths就是三维
                        paths.append(path)

    elif pathing == "分层算法":
        for GT in earth.gateways:
            for destination in earth.gateways:
                if GT != destination:
                    if destination.linkedSat[0] is not None and GT.linkedSat[0] is not None:
                        # if GT.linkedSat[1].ID =='45_3' and destination.linkedSat[1].ID =='68_3':
                        path = layer_routing(earth, graph, GT, destination)  # todo
                        # 这里的path是个2维数组  [['Aalborg', 9.98, 57.01], ['43_18', 19.74356460655839, 35.86580209291534], ['1_3', 20.2564353934416, 35.86580209291534], ['44_18', 24.743564606558387, 35.86580209291534], ['Nemea', 22.66, 37.82]]
                        GT.paths[destination.name] = path
                        # paths就是3维
                        paths.append(path)
    paths
    for GT in earth.gateways:
        earth.path[GT.name] = GT.paths
        # 查看所有网关之间相互的路径
    earth.path

    # add ISl references to all satellites and adjust data rate to GTs
    sats = []
    for plane in earth.LEO:
        for sat in plane.sats:
            sats.append(sat)

    fiveNeighbors = ([0], [])

    for plane in earth.LEO:
        for sat in plane.sats:
            if sat.linkedGT is not None:
                sat.adjustDownRate()
                # make a process for the GSL from sat to GT
                sat.sendBlocksGT.append(sat.env.process(sat.sendBlock((sat.GTDist, sat.linkedGT), False)))
            neighbors = list(nx.neighbors(graph, sat.ID))
            if len(neighbors) == 5:
                fiveNeighbors[0][0] += 1
                fiveNeighbors[1].append(neighbors)
            itt = 0
            for sat2 in sats:
                if sat2.ID in neighbors:
                    dataRate = nx.path_weight(graph, [sat2.ID, sat.ID], "dataRateOG")
                    distance = nx.path_weight(graph, [sat2.ID, sat.ID], "slant_range")
                    # check if satellite is inter- or intra-plane
                    if sat2.in_plane == sat.in_plane:
                        sat.intraSats.append((distance, sat2, dataRate))
                        # make a send buffer for intra ISL ([self.env.event()], [DataBlock(0, 0, "0", 0)], 0)
                        sat.sendBufferSatsIntra.append(([sat.env.event()], [], sat2.ID))
                        # make a process for intra ISL
                        sat.sendBlocksSatsIntra.append(
                            sat.env.process(sat.sendBlock((distance, sat2, dataRate), True, True)))
                    else:
                        sat.interSats.append((distance, sat2, dataRate))
                        # make a send buffer for inter ISL ([self.env.event()], [DataBlock(0, 0, "0", 0)], 0)
                        sat.sendBufferSatsInter.append(([sat.env.event()], [], sat2.ID))
                        # make a process for inter ISL
                        sat.sendBlocksSatsInter.append(
                            sat.env.process(sat.sendBlock((distance, sat2, dataRate), True, False)))

                    itt += 1
                    if itt == len(neighbors):
                        break

    bottleneck2, minimum2 = findBottleneck(paths[1], earth, False)
    bottleneck1, minimum1 = findBottleneck(paths[0], earth, False, minimum2)

    for GT in earth.gateways:
        mins = []
        if GT.linkedSat[0] is not None:
            # for pathKey in GT.paths:
            #     _, minimum = findBottleneck(GT.paths[pathKey], earth)
            #     mins.append(minimum)
            if GT.dataRate < GT.linkedSat[1].downRate:
                GT.getTotalFlow(1, "Step", 1, GT.dataRate, fraction)  # using data rate of the GSL uplink
            else:
                GT.getTotalFlow(1, "Step", 1, GT.linkedSat[1].downRate, fraction)  # using data rate of the GSL downlink

            # alternative initializers for the generated flow:
            # GT.getTotalFlow(1, "Step", 1, np.amin(mins), fraction) # using the data rate of the path capacity
            # GT.getTotalFlow(1, "Step", 1, GT.linkedSat[1].downRate, fraction) # using data rate of the GSL downlink
            # GT.getTotalFlow(1, "Step", 1, GT.dataRate, fraction)  # using data rate of the GSL uplink

    # ensure fraction table is created and can adhere to constraints given uplink and downlink.
    # the fractions table is currently unused but is needed if select generators and receivers are used in Earth innit
    # earth.setReceiveFractions()
    #  , bottleneck1, bottleneck2
    return earth, graph


def findBottleneck(path, earth, plot=False, minimum=None):
    # Find the bottleneck of a route.
    bottleneck = [[], [], [], []]
    for GT in earth.gateways:
        if GT.name == path[0][0]:
            bottleneck[0].append(str(path[0][0].split(",")[0]) + "," + str(path[1][0]))
            bottleneck[1].append(GT.dataRate)
            bottleneck[2].append(GT.latitude)
            if minimum:
                bottleneck[3].append(minimum / GT.dataRate)

    for i, step in enumerate(path[1:], 1):
        for orbit in earth.LEO:
            for satellite in orbit.sats:
                if satellite.ID == step[0]:

                    for sat in satellite.interSats:
                        if sat[1].ID == path[i + 1][0]:
                            bottleneck[0].append(str(path[i][0]) + "," + str(path[i + 1][0]))
                            bottleneck[1].append(sat[2])
                            bottleneck[2].append(satellite.latitude)
                            if minimum:
                                bottleneck[3].append(minimum / sat[2])
                    for sat in satellite.intraSats:
                        if sat[1].ID == path[i + 1][0]:
                            bottleneck[0].append(str(path[i][0]) + "," + str(path[i + 1][0]))
                            bottleneck[1].append(sat[2])
                            bottleneck[2].append(satellite.latitude)
                            if minimum:
                                bottleneck[3].append(minimum / sat[2])
    for GT in earth.gateways:
        if GT.name == path[-1][0]:
            bottleneck[0].append(str(path[-2][0]) + "," + str(path[-1][0].split(",")[0]))
            bottleneck[1].append(GT.linkedSat[1].downRate)
            bottleneck[2].append(GT.latitude)
            if minimum:
                bottleneck[3].append(minimum / GT.dataRate)

    if plot:
        earth.plotMap(True, True, path, bottleneck)
        plt.show()

    minimum = np.amin(bottleneck[1])
    return bottleneck, minimum


def create_Constellation(specific_constellation, env):
    if specific_constellation == "small":  # Small Walker star constellation for tests.
        print("Using small walker Star constellation")
        P = 3  # Number of orbital planes
        N_p = 4  # Number of satellites per orbital plane
        N = N_p * P  # Total number of satellites
        height = 1000e3  # Altitude of deployment for each orbital plane (set to the same altitude here)
        inclination_angle = 53  # Inclination angle for the orbital planes, set to 90 for Polar
        Walker_star = True  # Set to True for Walker star and False for Walker Delta
        min_elevation_angle = 30

    elif specific_constellation == "Kepler":
        print("Using Kepler constellation design")
        P = 7
        N_p = 20
        N = N_p * P
        height = 600e3
        inclination_angle = 98.6
        Walker_star = True
        min_elevation_angle = 30

    elif specific_constellation == "Iridium_NEXT":
        print("Using Iridium NEXT constellation design")
        P = 6
        N_p = 11
        N = N_p * P
        height = 780e3
        inclination_angle = 86.4
        Walker_star = True
        min_elevation_angle = 30

    elif specific_constellation == "OneWeb":
        print("Using OneWeb constellation design")
        P = 18
        N = 648
        N_p = int(N / P)
        height = 1200e3
        inclination_angle = 86.4
        Walker_star = True
        min_elevation_angle = 30

    elif specific_constellation == "Starlink":  # Phase 1 550 km altitude orbit shell
        print("Using Starlink constellation design")
        P = 72
        N = 1512
        N_p = int(N / P)
        height = 550e3
        inclination_angle = 70
        Walker_star = False
        min_elevation_angle = 25

    elif specific_constellation == "Test":
        print("Using a test constellation design")
        P = 30  # Number of orbital planes
        N = 1200  # Total number of satellites
        N_p = int(N / P)  # Number of satellites per orbital plane
        height = 600e3  # Altitude of deployment for each orbital plane (set to the same altitude here)
        inclination_angle = 86.4  # Inclination angle for the orbital planes, set to 90 for Polar
        Walker_star = True  # Set to True for Walker star and False for Walker Delta
        min_elevation_angle = 30
    else:
        print("Not valid Constellation Name")
        P = np.NaN
        N_p = np.NaN
        N = np.NaN
        height = np.NaN
        inclination_angle = np.NaN
        Walker_star = False
        exit()

    distribution_angle = 2 * math.pi  # Angle in which the orbital planes are distributed in

    if Walker_star:
        distribution_angle /= 2
    orbital_planes = []

    # Add orbital planes and satellites
    # Orbital_planes.append(orbital_plane(0, height, 0, math.radians(inclination_angle), N_p, min_elevation_angle, 0))
    for i in range(0, P):
        orbital_planes.append(
            OrbitalPlane(str(i), height, i * distribution_angle / P, math.radians(inclination_angle), N_p,
                         min_elevation_angle, str(i) + '_', env))

    return orbital_planes


###############################################################################
###############################  Create Graph   ###############################
###############################################################################


def get_direction(Satellites):
    '''
    Gets the direction of the satellites so each transceiver antenna can be set to one direction.
    '''
    N = len(Satellites)
    direction = np.zeros((N, N), dtype=np.int8)
    for i in range(N):
        epsilon = -Satellites[i].inclination  # orbital plane inclination
        for j in range(N):
            direction[i, j] = np.sign(Satellites[i].y * math.sin(epsilon) +
                                      Satellites[i].z * math.cos(epsilon) - Satellites[j].y * math.sin(epsilon) -
                                      Satellites[j].z * math.cos(epsilon))
    return direction


def get_pos_vectors_omni(Satellites):
    '''
    Given a list of satellites returns a list with x, y, z coordinates and the plane where they are (meta)
    '''
    N = len(Satellites)
    Positions = np.zeros((N, 3))
    meta = np.zeros(N, dtype=np.int_)
    for n in range(N):
        # Satellites[n].rotate_axes([1,0,0],-Orbital_planes[1].inclination)
        Positions[n, :] = [Satellites[n].x, Satellites[n].y, Satellites[n].z]
        meta[n] = Satellites[n].in_plane

    return Positions, meta


def get_slant_range(edge):
    return (edge.slant_range)


@numba.jit  # Using this decorator you can mark a function for optimization by Numba's JIT compiler
def get_slant_range_optimized(Positions, N):
    '''
    returns a matrix with the all the distances between the satellites (optimized)
    '''
    slant_range = np.zeros((N, N))
    for i in range(N):
        slant_range[i, i] = math.inf
        for j in range(i + 1, N):
            slant_range[i, j] = np.linalg.norm(Positions[i, :] - Positions[j, :])
    slant_range += np.transpose(slant_range)
    return slant_range


@numba.jit  # Using this decorator you can mark a function for optimization by Numba's JIT compiler
def los_slant_range(_slant_range, _meta, _max, _Positions):
    '''
    line of sight slant range
    '''
    _slant_range_new = np.copy(_slant_range)
    _N = len(_slant_range)
    for i in range(_N):
        for j in range(_N):
            if _slant_range_new[i, j] > _max[_meta[i], _meta[j]]:
                _slant_range_new[i, j] = math.inf
    return _slant_range_new


def get_data_rate(_slant_range_los, interISL):
    """
    Given a matrix of slant ranges returns a matrix with all the shannon dataRates possibles between all the satellites.
    """
    speff_thresholds = np.array(
        [0, 0.434841, 0.490243, 0.567805, 0.656448, 0.789412, 0.889135, 0.988858, 1.088581, 1.188304, 1.322253,
         1.487473, 1.587196, 1.647211, 1.713601, 1.779991, 1.972253, 2.10485, 2.193247, 2.370043, 2.458441,
         2.524739, 2.635236, 2.637201, 2.745734, 2.856231, 2.966728, 3.077225, 3.165623, 3.289502, 3.300184,
         3.510192, 3.620536, 3.703295, 3.841226, 3.951571, 4.206428, 4.338659, 4.603122, 4.735354, 4.933701,
         5.06569, 5.241514, 5.417338, 5.593162, 5.768987, 5.900855])
    lin_thresholds = np.array(
        [1e-10, 0.5188000389, 0.5821032178, 0.6266138647, 0.751622894, 0.9332543008, 1.051961874, 1.258925412,
         1.396368361, 1.671090614, 2.041737945, 2.529297996, 2.937649652, 2.971666032, 3.25836701, 3.548133892,
         3.953666201, 4.518559444, 4.83058802, 5.508076964, 6.45654229, 6.886522963, 6.966265141, 7.888601176,
         8.452788452, 9.354056741, 10.49542429, 11.61448614, 12.67651866, 12.88249552, 14.48771854, 14.96235656,
         16.48162392, 18.74994508, 20.18366364, 23.1206479, 25.00345362, 30.26913428, 35.2370871, 38.63669771,
         45.18559444, 49.88844875, 52.96634439, 64.5654229, 72.27698036, 76.55966069, 90.57326009])

    pathLoss = 10 * np.log10((4 * math.pi * _slant_range_los * interISL.f / Vc) ** 2)  # Free-space pathloss in dB
    snr = 10 ** ((interISL.maxPtx_db + interISL.G - pathLoss - interISL.No) / 10)  # SNR in times
    shannonRate = interISL.B * np.log2(1 + snr)  # data rates matrix in bits per second

    speffs = np.zeros((len(_slant_range_los), len(_slant_range_los)))

    for n in range(len(_slant_range_los)):
        for m in range(len(_slant_range_los)):
            feasible_speffs = speff_thresholds[np.nonzero(lin_thresholds <= snr[n, m])]
            if feasible_speffs.size == 0:
                speffs[n, m] = 0
            else:
                speffs[n, m] = interISL.B * feasible_speffs[-1]

    return speffs * ISL


def markovianMatchingTwo(earth):
    '''
    Returns a list of edge class elements. Each edge stands for a connection between two satellites. On that class
    the slant range and the data rate between both satellites are stored as attributes.
    This function is for satellites with two transceivers antennas that will enable two inter-plane ISL each one
    in a different direction.
    Intra-plane ISL are also computed and returned in _A_Markovian list

    It is not the optimal solution, but it is from 10 to 1000x faster.
    Minimizes the total cost of the constellation matching problem.
    '''

    _A_Markovian = []  # list with all the
    Satellites = []  # list with all the satellites
    W_M = []  # list with the distances of every possible link between sats
    covered = set()  # Set with the connections already covered

    for plane in earth.LEO:
        for sat in plane.sats:
            Satellites.append(sat)

    N = len(Satellites)

    interISL = RFlink(
        frequency=26e9,
        bandwidth=500e6,
        maxPtx=10,
        aDiameterTx=0.26,
        aDiameterRx=0.26,
        pointingLoss=0.3,
        noiseFigure=2,
        noiseTemperature=290,
        min_rate=10e3
    )

    # max slant range for each orbit
    ###########################################################
    M = len(earth.LEO)  # Number of planes in LEO
    Max_slnt_rng = np.zeros((M, M))  # All ISL slant ranges must me lowe than 'Max_slnt_rng[i, j]'

    Orb_heights = []
    for plane in earth.LEO:
        Orb_heights.append(plane.h)
        maxSlantRange = plane.sats[0].maxSlantRange()

    for _i in range(M):
        for _j in range(M):
            Max_slnt_rng[_i, _j] = (np.sqrt((Orb_heights[_i] + Re) ** 2 - Re ** 2) +
                                    np.sqrt((Orb_heights[_j] + Re) ** 2 - Re ** 2))

    # Get data rate old method
    ###########################################################
    direction = get_direction(Satellites)  # get both directions of the satellites to use the two transceivers
    Positions, meta = get_pos_vectors_omni(Satellites)  # position and plane of all the satellites
    slant_range = get_slant_range_optimized(Positions, N)  # matrix with all the distances between satellties
    slant_range_los = los_slant_range(slant_range, meta, Max_slnt_rng,
                                      Positions)  # distance matrix but if d>dMax, d=infinite
    shannonRate = get_data_rate(slant_range_los, interISL)  # max dataRate

    '''
    Compute all possible edges between different plane satellites whose transceiver antennas are free.
    if slant range > max slant range then that edge is not added
    '''
    ###########################################################
    for i in range(N):
        for j in range(i + 1, N):
            if Satellites[i].in_plane != Satellites[j].in_plane and ((i, direction[i, j]) not in covered) and (
                    (j, direction[j, i]) not in covered):
                if slant_range_los[i, j] < 6000e3:  # math.inf:
                    W_M.append(edge(Satellites[i].ID, Satellites[j].ID, slant_range_los[i, j], direction[i, j],
                                    direction[j, i], shannonRate[i, j]))

    W_sorted = sorted(W_M, key=get_slant_range)

    # from all the possible links adds only the uncovered with the best weight possible
    ###########################################################
    while W_sorted:
        if ((W_sorted[0].i, W_sorted[0].dji) not in covered) and ((W_sorted[0].j, W_sorted[0].dij) not in covered):
            _A_Markovian.append(W_sorted[0])
            covered.add((W_sorted[0].i, W_sorted[0].dji))
            covered.add((W_sorted[0].j, W_sorted[0].dij))
        W_sorted.pop(0)

    # add intra-ISL edges
    ###########################################################
    nPlanes = len(earth.LEO)
    for plane in earth.LEO:
        nPerPlane = len(plane.sats)
        for sat in plane.sats:
            sat.findNeighbours(earth)

            # upper neighbour
            i = sat.in_plane * nPerPlane + sat.i_in_plane

            j = sat.upper.in_plane * nPerPlane + sat.upper.i_in_plane

            _A_Markovian.append(edge(sat.ID, sat.upper.ID,  # satellites IDs
                                     slant_range_los[i, j],  # distance between satellites
                                     direction[i, j], direction[j, i],  # directions
                                     shannonRate[i, j]))  # Max dataRate

            # lower neighbour
            j = sat.lower.in_plane * nPerPlane + sat.lower.i_in_plane

            _A_Markovian.append(edge(sat.ID, sat.lower.ID,  # satellites IDs
                                     slant_range_los[i, j],  # distance between satellites
                                     direction[i, j], direction[j, i],  # directions
                                     shannonRate[i, j]))  # Max dataRate

    return _A_Markovian


def degrade_random_satellite_links(global_graph, num_satellites, degrade_factor=0.1):
    # 1. 获取所有卫星节点ID
    all_sat_ids = []
    for n in global_graph.nodes:
        a = global_graph.nodes[n]
        if 'sat' in a:
            if isinstance(a['sat'], Satellite):
                all_sat_ids.append(n)
    # 2. 随机选出num_satellites个卫星
    selected_sats = random.sample(all_sat_ids, min(num_satellites, len(all_sat_ids)))
    # 3. 遍历每个卫星，降低其所有相关链路速率
    for sat_id in selected_sats:
        for neighbor in global_graph.neighbors(sat_id):
            edge_data = global_graph[sat_id][neighbor]
            if 'dataRate' in edge_data:
                if 'dataRateOG' in edge_data:
                    # 直接使用原始数据率进行降低
                    original_rate = edge_data['dataRateOG']  # 原始数据率 (bps)
                    degraded_rate = original_rate * degrade_factor  # 降低到原来的degrade_factor倍
                    edge_data['dataRateOG'] = degraded_rate  # 更新降低后的原始数据率
                    edge_data['dataRate'] = 1 / degraded_rate  # 更新用于路径计算的倒数形式
                else:
                    # 如果没有原始数据率，则直接处理倒数形式
                    old_rate = edge_data['dataRate']  # 当前是倒数形式 (1/bps)
                    edge_data['dataRate'] = old_rate / degrade_factor  # 增大倒数，相当于降低实际速率
    print(f'已随机降低{len(selected_sats)}个卫星的链路速率至原来的{degrade_factor}倍')
    return global_graph


def createGraph(earth):
    '''
    Each satellite has two transceiver antennas that are connected to the closest satellite in east and west direction to a satellite
    from another plane (inter-ISL). Each satellite also has anoteher two transceiver antennas connected to the previous and to the
    following satellite at their orbital plane (intra-ISL).
    A graph is created where each satellite is a node and each connection is an edge with a specific weight based either on the
    inverse of the maximum data rate achievable, total distance or number of hops.
    '''
    g = nx.Graph()

    # add LEO constellation
    ###############################
    for plane in earth.LEO:
        for sat in plane.sats:
            g.add_node(sat.ID, sat=sat)

    # add gateways and GSL edges
    ###############################
    for GT in earth.gateways:
        if GT.linkedSat[1]:
            g.add_node(GT.name, GT=GT)  # add GT as node
            g.add_edge(GT.name, GT.linkedSat[1].ID,  # add GT linked sat as edge
                       slant_range=GT.linkedSat[0],  # slant range
                       invDataRate=1 / GT.dataRate,  # Inverse of dataRate
                       dataRateOG=GT.dataRate,  # original shannon dataRate
                       hop=1,  # in case we just want to count hops
                       latency=1)  # the latency is based on the current queue size plus 1, the data rate, and the length of the link
        # else:
        # print(GT.name + ' has no linked satellite :(')

    # add inter-ISL and intra-ISL edges
    ###############################
    markovEdges = markovianMatchingTwo(earth)
    for markovEdge in markovEdges:
        g.add_edge(markovEdge.i, markovEdge.j,  # source and destination IDs
                   slant_range=markovEdge.slant_range,  # slant range
                   dataRate=1 / markovEdge.shannonRate,  # Inverse of dataRate
                   dataRateOG=markovEdge.shannonRate,  # Original shannon datRate
                   hop=1,  # in case we just want to count hops
                   latency=1)

    return g


def getShortestPath(source, destination, weight, g):
    '''
    Gives you the shortest path between a source and a destination and plots it if desired.
    Uses the 'dijkstra' algorithm to compute the sortest path, where the total weight of the path can be either the sum of inverse
    of the maximumm dataRate achevable, the total slant range or the number of hops taken between source and destination.

    returns a list where each element is a sublist with the name of the node, its longitude and its latitude.
    '''

    path = []
    try:
        shortest = nx.shortest_path(g, source, destination,
                                    weight=weight)  # computes the shortest path [dataRate, slant_range, hops]
        for hop in shortest:  # pre process the data so it can be used in the future
            key = list(g.nodes[hop])[0]
            if shortest.index(hop) == 0 or shortest.index(hop) == len(shortest) - 1:
                path.append([hop, g.nodes[hop][key].longitude, g.nodes[hop][key].latitude])
            else:
                path.append([hop, math.degrees(g.nodes[hop][key].longitude), math.degrees(g.nodes[hop][key].latitude)])
    except:
        print('No path between ' + source + ' and ' + destination + ', check the graph to see more details.')
        return -1
    return path


def plotShortestPath(earth, path):
    earth.plotMap(True, True, path=path)
    plt.savefig('popMap_{}.pdf'.format(500), dpi=500)
    plt.show()


def normalize(arr, t_min, t_max):
    norm_arr = []
    diff = t_max - t_min
    diff_arr = max(arr) - min(arr)
    for i in arr:
        temp = (((i - min(arr)) * diff) / diff_arr) + t_min
        norm_arr.append(temp)
    return norm_arr


def plotLatencies(percentages, pathing, savePath):
    '''
    Bar plot where each bar is a scenario with a different nº of gateways and where each color represents one of the three latencies.
    '''
    # plot percent stacked barplot
    barWidth = 0.85
    r = percentages['GTnumber']
    numbers = percentages['GTnumber']
    GTnumber = len(r)

    plt.bar(r, percentages['Propagation time'], color='#b5ffb9', edgecolor='white', width=barWidth,
            label="Propagation time")  # Propagation time
    plt.bar(r, percentages['Queue time'], bottom=percentages['Propagation time'], color='#f9bc86',  # Queue time
            edgecolor='white', width=barWidth, label="Queue time")
    plt.bar(r, percentages['Transmission time'],
            bottom=[i + j for i, j in zip(percentages['Propagation time'],  # Tx time
                                          percentages['Queue time'])], color='#a3acff', edgecolor='white',
            width=barWidth, label="Transmission time")

    # Custom x axis
    plt.xticks(numbers)
    plt.xlabel("Nº of gateways")
    plt.ylabel('Latency')

    # Add a legend
    plt.legend(loc='lower left')

    # Show and save graphic
    plt.savefig(
        savePath + '{}_gatewaysTotal.png'.format(GTnumber))

    data = {"numb gateways": r, "prop delay": percentages['Propagation time'], "Queue delay": percentages['Queue time'],
            "transmission delay": percentages['Transmission time']}
    d = pd.DataFrame(data=data)
    d.to_csv(savePath + "delayFractions.csv")
    # try:
    #     plt.savefig('Latency3/{}/Percentages_{}_gateways.png'.format(pathing, GTnumber))
    # except:
    #     plt.savefig('./Code/Latency3/{}/Percentages_{}_gateways.png'.format(pathing, GTnumber))
    # plt.show()

# 定义快照类
class SatsForPickle:
    def __init__(self, sat):
        self.ID = getattr(sat, 'ID', None)
        self.max_load = getattr(sat, 'max_load', None)
        self.x = getattr(sat, 'x', None)
        self.y = getattr(sat, 'y', None)
        self.in_Area = getattr(sat, 'in_Area', None)
        self.load_per_second = getattr(sat, 'load_per_second', None)
        self.queue_length = getattr(sat, 'queue_length', None)
        self.latitude = getattr(sat, 'latitude', None)
        self.longitude = getattr(sat, 'longitude', None)

class GatewaysForPickle:
    def __init__(self, gw):
        self.ID = getattr(gw, 'ID', None)
        self.name = getattr(gw, 'name', None)
        self.x = getattr(gw, 'x', None)
        self.y = getattr(gw, 'y', None)
        self.latitude = getattr(gw, 'latitude', None)
        self.longitude = getattr(gw, 'longitude', None)
        
        
# ="Results/overall_results.csv"
def save_overall_results(results,all_sats, filename):
    """
    保存总体端到端延时、吞吐量、丢包率到csv文件
    """
     # 计算全局平均每秒负载
    total = 0
    count = 0
    active_sat_count = 0
    for sat in all_sats:
        sat_sum = sum(sat.load_per_second)
        if sat_sum > 0:  # 只统计有负载的卫星
            total += sat_sum
            count += len(sat.load_per_second)
            active_sat_count += 1
    a = total / count if count else 0
    b = total / (1512*simulation_time) #所有卫星 
    print(f"参与统计的卫星数: {active_sat_count}")
    
    # 计算队列超门限概率
    threshold = 500  
    total_samples = 0
    over_threshold_samples = 0
    
    for sat in all_sats:
        for load_value in sat.load_per_second:
            total_samples += 1
            if load_value > threshold:
                over_threshold_samples += 1
    
    queue_over_threshold_prob = (over_threshold_samples / total_samples) if total_samples > 0 else 0
    #print(f"队列超门限概率: {queue_over_threshold_prob:.4f} ({over_threshold_samples}/{total_samples})")
    
    row = {
        "mean_latency": results.meanTotalLatency,
        "throughput_Mbps": results.throughput,
        "lossRate": results.lossRate,
        "received_blocks_rate": 1- results.lossRate,
        "load_per_second_per_sat": a,
        "load_per_second_per_sat_all": b,
        "queue_over_threshold_prob": queue_over_threshold_prob,
        "产生的数据包": len(createdBlocks),
        "传输的数据包": len(receivedDataBlocks)
    }
    df = pd.DataFrame([row])
    # 🔥 修复：每次都写表头，确保CSV格式完整
    df.to_csv(filename, mode='w', header=True, index=False)


def print_packets_per_second_stats():
    """
    打印每秒成功传输的数据包统计信息
    """
    global packets_per_second
    
    if not packets_per_second:
        print("\n" + "="*80)
        print("📊 每秒成功传输数据包统计")
        print("="*80)
        print("⚠️ 没有成功传输的数据包")
        print("="*80)
        return
    
    print("\n" + "="*80)
    print("📊 每秒成功传输数据包统计")
    print("="*80)
    
    # 按时间顺序排序
    sorted_seconds = sorted(packets_per_second.keys())
    
    # 计算统计信息
    total_packets = sum(packets_per_second.values())
    avg_packets = total_packets / len(packets_per_second)
    max_packets = max(packets_per_second.values())
    min_packets = min(packets_per_second.values())
    max_second = max(packets_per_second, key=packets_per_second.get)
    min_second = min(packets_per_second, key=packets_per_second.get)
    
    # 打印总体统计
    print(f"\n📈 总体统计:")
    print(f"  - 仿真时长: {max(sorted_seconds) + 1} 秒")
    print(f"  - 总成功传输数据包: {total_packets} 个")
    print(f"  - 平均每秒传输: {avg_packets:.2f} 个")
    print(f"  - 最大每秒传输: {max_packets} 个 (第 {max_second} 秒)")
    print(f"  - 最小每秒传输: {min_packets} 个 (第 {min_second} 秒)")
    
    # 打印详细数据
    print(f"\n📋 详细数据 (每秒):")
    print(f"{'时间(秒)':<10} {'成功传输数量':<15} {'柱状图':<50}")
    print("-" * 80)
    
    for second in sorted_seconds:
        count = packets_per_second[second]
        # 创建简单的柱状图
        bar_length = int((count / max_packets) * 40) if max_packets > 0 else 0
        bar = "█" * bar_length
        print(f"{second:<10} {count:<15} {bar}")
    
    print("="*80)
    
    # 保存到文件（可选）
    try:
        with open("packets_per_second_stats.txt", "w", encoding="utf-8") as f:
            f.write("每秒成功传输数据包统计\n")
            f.write("="*80 + "\n\n")
            f.write(f"总体统计:\n")
            f.write(f"  - 仿真时长: {max(sorted_seconds) + 1} 秒\n")
            f.write(f"  - 总成功传输数据包: {total_packets} 个\n")
            f.write(f"  - 平均每秒传输: {avg_packets:.2f} 个\n")
            f.write(f"  - 最大每秒传输: {max_packets} 个 (第 {max_second} 秒)\n")
            f.write(f"  - 最小每秒传输: {min_packets} 个 (第 {min_second} 秒)\n\n")
            f.write(f"详细数据:\n")
            f.write(f"{'时间(秒)':<10} {'成功传输数量':<15}\n")
            f.write("-" * 30 + "\n")
            for second in sorted_seconds:
                f.write(f"{second:<10} {packets_per_second[second]:<15}\n")
        print(f"📁 统计结果已保存到: packets_per_second_stats.txt")
    except Exception as e:
        print(f"⚠️ 保存文件时出错: {e}")


def plot_latency_hist(a, nima):
    # 设置中文字体（确保中文正常显示）
    plt.rcParams["font.family"] = ["SimHei"]
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

    # 3. 绘制直方图（概率密度函数 PDF）
    plt.figure(figsize=(8, 5))
    plt.hist(a, bins=50, density=True, color='skyblue', alpha=0.7, edgecolor='blue')

    # 添加统计信息（均值标记）
    mean_latency = np.mean(a)
    plt.axvline(mean_latency, color='red', linestyle='--', linewidth=1, label=f'均值: {mean_latency:.4f}秒')

    # 添加坐标轴标签和标题
    plt.xlabel(f'{nima} (秒)', fontsize=12)
    plt.ylabel('概率密度', fontsize=12)
    plt.title(f'5~6秒内产生数据包的{a}概率密度直方图', fontsize=14)

    # 添加图例和网格线
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    # 保存图片
    plt.savefig(f'{nima}_hist_5_6s.png', dpi=150, bbox_inches='tight')
    print(f"图片已保存为{nima}_hist_5_6s.png，请用图片查看器打开。")


def main():
    """
    This function is made to avoid problems with scope. everything in if __name__ = "__main__" is in global scope which
    can be an issue.
    """

    global generating_new_blocks
    #generating_new_blocks = True
    percentages = {'Queue time': [],
                   'Propagation time': [],
                   'Transmission time': [],
                   'GTnumber': []}

    inputParams = pd.read_csv("input.csv")

    locations = inputParams['Locations'].copy()
    print(len(locations))

    pathing = inputParams['Pathing'][0]  # possible pathing metrics: "slant_range", "dataRate", "hop", "latency".
    testType = inputParams['Test type'][0]
    testLength = inputParams['Test length'][0]
    # movement time should be in the order of 10's of hours when the test type is "Rates".
    # If the test is not 'Rates', the movement time is still kept large to avoid the constellation moving
    movementTime = movement

    print("movementTime:", movementTime)
    savePath1 = "./Results/latency Test/{} {}s/".format(pathing, int(testLength))

    if not os.path.exists(savePath1):
        # Create a new directory because it does not exist
        os.makedirs(savePath1)

    savePath2 = savePath1 + "{}/".format(testType)

    if not os.path.exists(savePath2):
        # Create a new directory because it does not exist
        os.makedirs(savePath2)

    # blockPath = "./Results/Congestion_test/{}{}{}{}s/".format(pathing,K,GTnumber,int(testLength))
    # if not os.path.exists(blockPath):
    #     # Create a new directory because it does not exist
    #     os.makedirs(blockPath)

    if testType == "Rates":
        numberOfMovements = testLength
        simulationTimelimit = movementTime * numberOfMovements + 10
    else:
        simulationTimelimit = testLength

    for GTnumber in range(min_GTnumber,max_GTnumber):
    # 每次循环前清空全局变量
        generating_new_blocks = True
        upGSLRates.clear()
        downGSLRates.clear()
        interRates.clear()
        intraRate.clear()
        
        blockPath = "./Results/Congestion_test 单双/{}{}{}{}{}s/".format(pathing, K, GTnumber, int(testLength),liuliang_beishu)
        if not os.path.exists(blockPath):
            # Create a new directory because it does not exist
            os.makedirs(blockPath)

        env = simpy.Environment()
        
        # 清空每秒数据包统计（每次仿真开始时）
        global packets_per_second
        packets_per_second = {}

        inputParams['Locations'] = locations[:GTnumber]

        earth1, graph1 = initialize(env, 'Population Map/gpw_v4_population_count_rev11_2020_15_min.tif',
                                    'Gateways.csv', 500, inputParams, movementTime, locations)

        progress = env.process(simProgress(simulationTimelimit, env))

        startTime = time.time()
        env.run(simulationTimelimit)  # 数据包产生和传输的时间

        generating_new_blocks = False  # 此处需要链接到数据包的产生进程，目的是停止数据包的产生
        print("等待数据包传输完毕")

        env.run(until= simulationTimelimit + simulation_time ) # 确保之前产生的数据包都传输的完

        timeToSim = time.time() - startTime

        # 调用绘制卫星负载分布图函数
        #plot_satellite_load_distribution(earth1, "sat_max_loads_interactive.html")
        if testType == "Rates":
            ratesPath = "./Results/Rates Test/"
            if not os.path.exists(ratesPath):
                # Create a new directory because it does not exist
                os.makedirs(ratesPath)
            data = {"upGSLRates": upGSLRates}
            d = pd.DataFrame(data=data)
            d.to_csv(ratesPath + "UpLinkRates.csv")
            data = {"downGSLRates": downGSLRates}
            d = pd.DataFrame(data=data)
            d.to_csv(ratesPath + "DownLinkRates.csv")
            data = {"interRates": interRates}
            d = pd.DataFrame(data=data)
            d.to_csv(ratesPath + "InterLinkRates.csv")
            plt.clf()
            plt.hist(np.asarray(interRates) / 1e9, cumulative=1, histtype='step', density=True)
            plt.title('CDF - Inter plane ISL data rates')
            plt.ylabel('Empirical CDF')
            plt.xlabel('Data rate [Gbps]')
            plt.savefig(ratesPath + "InterRatesCDF.png")

            plt.clf()
            plt.hist(np.asarray(upGSLRates) / 1e9, cumulative=1, histtype='step', density=True)
            plt.title('CDF - Uplink data rates')
            plt.ylabel('Empirical CDF')
            plt.xlabel('Data rate [Gbps]')
            plt.savefig(ratesPath + "UpLinkRatesCDF.png")

            plt.clf()
            plt.hist(np.asarray(downGSLRates) / 1e9, cumulative=1, histtype='step', density=True)
            plt.title('CDF - Downlink data rates')
            plt.ylabel('Empirical CDF')
            plt.xlabel('Data rate [Gbps]')
            plt.savefig(ratesPath + "DownLinkRatesCDF.png")
            plt.clf()

        else:
            results = getBlockTransmissionStats(timeToSim, inputParams['Locations'], inputParams['Constellation'][0])
            # 这里遍历所有的卫星点，将卫星的dropped_blocksbyoverflow和dropped_blocksbytime和dropped_blocksbyoverflow相加
            all_sats = []
 
            for plane in earth1.LEO:
                for sat in plane.sats:
                    all_sats.append (sat)

            save_overall_results(results, all_sats,blockPath + "overall_results.csv")

            total_dropped_blocks = 0
            total_dropped_blocksbyoverflow = 0
            total_dropped_blocksbytime = 0
            total_dropped_blocksbynoway = 0

            for plane in earth1.LEO:
                for sat in plane.sats:
                    if sat.dropped_blocksbyoverflow > 0:
                        print(f"sat{sat.ID} 和 该卫星的丢包数量：{sat.dropped_blocksbyoverflow}")

                    dropped_blocksbyoverflow = sat.dropped_blocksbyoverflow
                    dropped_blocksbytime = sat.dropped_blocksbytime
                    total_dropped_blocksbynoway = sat.dropped_blocksbynoway

                    total_dropped_blocksbytime += dropped_blocksbytime
                    total_dropped_blocksbyoverflow += dropped_blocksbyoverflow
                    total_dropped_blocksbynoway += total_dropped_blocksbynoway

                    total_dropped_blocks = total_dropped_blocks + dropped_blocksbyoverflow + dropped_blocksbytime + total_dropped_blocksbynoway

            print(f"total_dropped_blocks{total_dropped_blocks}")
            print(f"total_dropped_blocksbyoverflow{total_dropped_blocksbyoverflow}")
            print(f"total_dropped_blocksbynoway{total_dropped_blocksbynoway}")
            print(f"total_dropped_blocksbytime{total_dropped_blocksbytime}")

            # 这里要求你画出每个卫星的平均队列长度，可视化成直方图，不需要保存，直接显示


            # xs = [l for l in range(len(allLatencies))]
            # plt.figure()
            # plt.scatter(xs, allLatencies, c='b')
            # plt.ylabel('Latency')

            # data = {"latencies": pathBlocks[0]}
            # d = pd.DataFrame(data=data)
            # d.to_csv(savePath1 + "pathLatencies_{}gateways.csv".format(GTnumber))

            # data = {"latencies": allLatencies}
            # d = pd.DataFrame(data=data)
            # d.to_csv(savePath1 + "allLatencies_{}gateways.csv".format(GTnumber))

            # plt.savefig(savePath1 + '{}/{}_gateways.png'.format(testType, GTnumber))
            # plt.clf()
            # plt.close()

            # add data for percentages plot
            percentages['Queue time'].append(results.meanQueueLatency)  # perQueueLatency)
            percentages['Propagation time'].append(results.meanPropLatency)  # perPropLatency)
            percentages['Transmission time'].append(results.meanTransLatency)  # perTransLatency)
            percentages['GTnumber'].append(GTnumber)



            blocks = []
            for block in receivedDataBlocks:
                if 0 <= block.checkPoints[-1] < 12:
                    blocks.append(block)

            # blocks =  [block for block in receivedDataBlocks if 5 <= block.creationTime < 10]

            print("createdBlocks总数：", len(createdBlocks))
            print("receivedDataBlocks总数：", len(receivedDataBlocks))

            # 仿真主流程结束后，打印所有关键仿真参数
            print("\n===== 仿真参数设置 =====")
            print(f"beishu (数据包大小倍数): {beishu}")
            print(f"LOAD_THRESHOLD (卫星最大数据包数): {LOAD_THRESHOLD}")
            print(f"W (分层权重): {W}")
            print(f"MAX_BLOCK_TRANSMIT_TIME (超时丢弃阈值): {MAX_BLOCK_TRANSMIT_TIME}")
            print(f"LOAD_layer (分层出入口阈值): {LOAD_layer}")
            print(f"K (路由算法): {K}")
            print(f"ISL (卫星间传输速率倍数): {ISL}")
            print(f"simulation_time (仿真虚拟时间): {simulation_time}")
            
            # 打印每秒成功传输数据包统计
            print_packets_per_second_stats()

            blockPath1 = "D:/pycharm project/MA-DRL_Routing_Simulator-main - 副本 - 副本 - 副本/Results/卫星网关对象/"
           
           
            # sats = []
            # for sat in all_sats:
            #     sats.append(SatsForPickle(sat))
            # np.save("{}sats_{}".format(blockPath1, GTnumber), np.asarray(sats), allow_pickle=True)
            
            # gateways = []
            # for gw in earth1.gateways:
            #     gateways.append(GatewaysForPickle(gw))
            # np.save("{}gateways_{}".format(blockPath1, GTnumber), np.asarray(gateways), allow_pickle=True)





            # save received data blocks as "BlocksForPickle" to use in external analysis
            blocks = []
            for block in receivedDataBlocks:
                blocks.append(BlocksForPickle(block))
            np.save("{}blocks_{}".format(blockPath, GTnumber), np.asarray(blocks), allow_pickle=True)
            all_blocks = []
            for block in createdBlocks:
                all_blocks.append(BlocksForPickle(block))
            np.save("{}all_blocks_{}".format(blockPath, GTnumber), np.asarray(all_blocks), allow_pickle=True)

           
            receivedDataBlocks.clear()
            createdBlocks.clear()

    if testType != "Rates":
        plotLatencies(percentages, pathing, savePath2)

def plot_packet_path(block, all_sats, gateways, title='路径图'):
    # 1. 提取路径上的卫星ID和网关
    path_ids = set()
    path_gws = []
    path_sats = []
    path_x = []
    path_y = []
    sat_loads = []
    for node in block.path:
        if hasattr(node, 'ID'):  # 卫星对象
            path_ids.add(node.ID)
            path_sats.append(node)
            path_x.append(node.x)
            path_y.append(node.y)
            sat_loads.append(getattr(node, 'max_load', 0))
        elif hasattr(node, 'name'):  # 网关对象
            path_gws.append(node)
            path_x.append(node.x)
            path_y.append(node.y)
        elif isinstance(node, (list, tuple)) and len(node) >= 3:
            # 可能是 [ID, lon, lat]，这里不处理
            pass

    # 2. 画图
    plt.figure(figsize=(10, 6))
    if path_sats:
        norm = Normalize(vmin=min(sat_loads), vmax=max(sat_loads))
        cmap = plt.get_cmap('cool')
        sc = plt.scatter([sat.x for sat in path_sats], [sat.y for sat in path_sats],
                         c=sat_loads, cmap=cmap, s=80, edgecolor='k', label='Satellites')
        cbar = plt.colorbar(sc, label='Relative Traffic Load (%)')
    # 网关
    if path_gws:
        plt.scatter([gw.x for gw in path_gws], [gw.y for gw in path_gws],
                    c='none', edgecolor='red', marker='x', s=180, linewidths=2, label='Gateways')
    # 路径
    plt.plot(path_x, path_y, color='deepskyblue', linewidth=3, zorder=5, label='Path')

    plt.legend(loc='lower left')
    plt.xticks([])
    plt.yticks([])
    plt.box(True)
    plt.title(title, fontsize=14, family='SimHei')
    plt.tight_layout()
    plt.show()
    
def plot_satellite_load_distribution(earth, filename="sat_max_loads_interactive.html", show_plot=True):
    """
    绘制卫星最大负载分布图

    参数:
    earth: 包含LEO卫星的地球对象
    filename: 保存HTML文件的名称，如果为None则不保存
    show_plot: 是否显示图表

    返回:
    fig: plotly图表对象
    """

    # 收集所有卫星的经度、纬度、max_load、ID
    sat_lons = []
    sat_lats = []
    sat_max_loads = []
    sat_ids = []
    for plane in earth.LEO:
        for sat in plane.sats:
            if sat.max_load > 0:  # 只画被用过的卫星
                lon = float(sat.longitude) * 180 / np.pi
                lat = float(sat.latitude) * 180 / np.pi
                sat_lons.append(lon)
                sat_lats.append(lat)
                sat_max_loads.append(sat.max_load)
                sat_ids.append(sat.ID)

    # 如果没有数据，返回None
    if not sat_max_loads:
        print("没有负载数据可以绘制")
        return None

    df = pd.DataFrame({
        "经度": sat_lons,
        "纬度": sat_lats,
        "最大队列长度": sat_max_loads,
        "卫星ID": sat_ids
    })

    fig = px.scatter(
        df,
        x="经度",
        y="纬度",
        color="最大队列长度",
        color_continuous_scale='YlOrRd',  # 黄-橙-红，红色最深
        range_color=[min(sat_max_loads), max(sat_max_loads)],
        hover_name="卫星ID",
        hover_data=["经度", "纬度", "最大队列长度"],
        title="卫星最大负载分布图（颜色越深表示负载越大，鼠标悬停显示ID和最大负载）"
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color='DarkSlateGrey')))
    fig.update_layout(
        xaxis=dict(title="经度 (°)", range=[-180, 180]),
        yaxis=dict(title="纬度 (°)", range=[-90, 90]),
        coloraxis_colorbar=dict(
            title="最大队列长度",
            tickvals=[min(sat_max_loads), max(sat_max_loads)],
            ticktext=[f"低（浅色）", f"高（深红）"]
        ),
        template="plotly_white"
    )

    if filename:
        fig.write_html(filename)

    if show_plot:
        fig.show()

    return fig



if __name__ == '__main__':
    main()
