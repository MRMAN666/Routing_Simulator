from Simulation单双工修改分层 import *
import math
import networkx as nx
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False    # 正常显示负号

class Area:
    '''
    Area类的核心作用
    管理一个区域内的所有卫星
    提供区域编号、边界、成员卫星等信息
    支持区域内/间的路由辅助功能
    '''
    def __init__(self, area_id):
        self.area_id = area_id
        self.sat_list = []       # 储存Area区域内的所有卫星对象
        self.adjacent_areas = [] #储存相邻的 Area对象
        self.orbit_range = (1, 72)     #设定区域内所容纳的卫星轨道数
        self.satnum_range = (1, 20)    #设定区域内每个轨道所容纳的卫星数
        self.boundary_sats = [] # 储存区域边界上的卫星对象（和其他区域有ISL的卫星）
        self.graph = None # 储存区域内卫星的图
        self.Area_g = None # 储存全体区域的图
        self.intra_routing_table = {} # 储存区域内路由表
        self.inter_routing_table = {} # 储存区域间路由表
        self.exit_entry_cache = {}
        
        # 多智能体区域PPO：每个区域拥有独立的PPO agent
        self.ppo_agent = None  # PPOAgent对象，负责本区域内的路由决策
         
     #现在按照经纬度划分
    def assign_areas_to_sats1(self, earth, F=None):
        """
        基于经纬度划分区域，将卫星分配到18个区域
        """
        # 区域经纬度边界（单位：度）
        lon_bounds = [90, 135, 180, -135, -90, -45, 0, 45, 90]  # 顺时针分段
        lat_north = (1, 55)
        lat_south = (-55, -1)

        for plane in earth.LEO:
            for sat in plane.sats:
                lon = float(sat.longitude) * 180 / math.pi
                lat = float(sat.latitude) * 180 / math.pi

                # 高纬度北
                if lat > 55 and lat <= 90:
                    if self.area_id == 0:
                        self.sat_list.append(sat)
                        sat.in_Area = self.area_id
                # 高纬度南
                elif lat < -55 and lat >= -90:
                    if self.area_id == 1:
                        self.sat_list.append(sat)
                        sat.in_Area = self.area_id
                # 低纬度
                else:
                    # 北区
                    if lat_north[0] <= lat <= lat_north[1]:
                        lat_type = 'north'
                    # 南区
                    elif lat_south[0] <= lat <= lat_south[1]:
                        lat_type = 'south'
                    else:
                        continue  # 跳过赤道附近的卫星

                    # 经度区段判断
                    for i in range(8):
                        lon_min = lon_bounds[i]
                        lon_max = lon_bounds[i+1]
                        # 处理经度跨180/-180的情况
                        if lon_min < lon_max:
                            in_lon = lon >= lon_min and lon < lon_max
                        else:
                            in_lon = lon >= lon_min or lon < lon_max
                        if in_lon:
                            # 区域编号：高纬度0/1，低纬度北2~9，低纬度南10~17
                            if lat_type == 'north':
                                area_idx = 2 + i
                            else:
                                area_idx = 10 + i
                            if self.area_id == area_idx:
                                self.sat_list.append(sat)
                                sat.in_Area = self.area_id
                            break
    def create_area_graph(self,earth,graph):
        '''
        创建区域内的图
        '''
        G = nx.Graph()
        # 循环范围内的卫星，添加区域内部的所有卫星结点
        for sat in self.sat_list:
            if sat.in_Area == self.area_id:
                G.add_node(sat.ID,sat = sat)
            #2.添加本区域内部的链路
            # 获取当前卫星的所有邻居（不论区域间或者内）
            neighbors = list(nx.neighbors(graph, sat.ID))
            # 转为卫星对象列表
            neighbor_objects = [graph.nodes[nid]['sat'] for nid in neighbors if 'sat' in graph.nodes[nid]]
            for i in neighbor_objects:
                #对在区域间的卫星进行建立连接
                if i in self.sat_list and graph.has_edge(sat.ID, i.ID) and not G.has_edge(sat.ID, i.ID) :
                    # 复用全局图的所有边属性
                    edge_attrs = graph[sat.ID][i.ID]
                    G.add_edge(sat.ID, i.ID, **edge_attrs)
        
        self.graph = G
       
    def find_boundary_sats_for_area(self,graph):
        """
                标记并收集本区域的边界卫星
                area: Area对象
                global_graph: 全局networkx图
        """    
        boundary_sat = set()
        for sat in self.sat_list:
            # 获取当前卫星的所有邻居（不论区域间或者内）
             neighbors = list(nx.neighbors(graph, sat.ID))
            # 转为卫星对象列表
             neighbor_objects = [graph.nodes[nid]['sat'] for nid in neighbors if 'sat' in graph.nodes[nid]]
             for neighbor in neighbor_objects:
                 if neighbor.in_Area != self.area_id:
                     boundary_sat.add(sat)  
                     
        self.boundary_sats =list(boundary_sat) 
            

            
            
        
        
                
           
       
        
        
                
                   
            
    
            
 
                
        
 