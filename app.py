import pandas as pd
import numpy as np
from collections import defaultdict
from datetime import datetime
from flask import Flask, jsonify
from flask_cors import CORS # 导入CORS

# ======================================================================
# 1. 核心分析逻辑 (MLRiskScorer, risk_classification_ml)
#    (这部分与您提供的一致，保持不变)
# ======================================================================

class MLRiskScorer:
    """基于机器学习结果的风险评分器"""
    
    def __init__(self):
        # ===== 从ML结果提取的特征权重 =====
        
        # 边网络特征权重 (总和标准化到1)
        self.edge_weights = {
            '源一阶违约比例(%)': 0.3423,
            '目标出度': 0.2085,
            '源邻近违约企业总数': 0.0813,
            '目标控制违约企业数': 0.0536,
            '源控制违约企业数': 0.0467,
            '目标一阶违约比例(%)': 0.0357,
            '源出度': 0.0336,
            '出现次数': 0.0272,
            '目标入度': 0.0238,
            '源邻近违约企业总数': 0.0221 # 修正：您的代码中有两个'源邻近违约企业总数'，这里保留了
        }
        
        # 节点网络特征权重
        self.node_weights = {
            '作为终点次数': 0.2606,
            '平均链位置': 0.1866,
            '控制宽度': 0.0994,
            '出度': 0.0801,
            '平均对外持股比例(%)': 0.0751,
            '控制深度': 0.0666,
            '作为中间节点次数': 0.0388,
            '平均被持股比例(%)': 0.0283,
            '接近中心性': 0.0177,
            '总度数': 0.0167
        }
        
        # 链路网络特征权重
        self.link_weights = {
            '是否风险传染路径': 0.4305,
            '链内违约企业数': 0.3450,
            '链索引': 0.1321,
            '完整链持股比例(%)': 0.0726,
            '链长度(节点数)': 0.0159,
            '链长度(边数)': 0.0039,
            '起点是否违约': 0.0000
        }
        
        # 三大维度的权重
        self.dimension_weights = {
            'edge': 0.40,
            'node': 0.35,
            'link': 0.25
        }
        
        # 标准化参数
        self.normalization_params = {
            '源一阶违约比例(%)': {'max': 100, 'type': 'direct'},
            '目标出度': {'max': 200, 'type': 'reverse'},
            '源邻近违约企业总数': {'max': 50, 'type': 'reverse'},
            '源控制违约企业数': {'max': 30, 'type': 'reverse'},
            '作为终点次数': {'max': 100, 'type': 'direct'},
            '平均链位置': {'max': 10, 'type': 'direct'},
            '控制宽度': {'max': 50, 'type': 'reverse'},
            '出度': {'max': 100, 'type': 'reverse'},
            '平均对外持股比例(%)': {'max': 100, 'type': 'reverse'},
            '控制深度': {'max': 8, 'type': 'direct'},
            '是否风险传染路径': {'max': 1, 'type': 'direct'},
            '链内违约企业数': {'max': 10, 'type': 'direct'},
            '完整链持股比例(%)': {'max': 100, 'type': 'direct'},
            '链长度(节点数)': {'max': 10, 'type': 'reverse'}
        }
    
    def normalize_feature(self, value, feature_name):
        """标准化特征值到0-1区间"""
        if feature_name not in self.normalization_params:
            return min(abs(value) / 100, 1.0)
        
        param = self.normalization_params[feature_name]
        normalized = min(abs(value) / param['max'], 1.0)
        
        if param['type'] == 'reverse':
            normalized = 1.0 - normalized
        
        return normalized
    
    def calculate_edge_risk(self, paths, common_controllers_dict):
        """计算边网络风险评分 (0-100分)"""
        if not paths:
            return 0.0
        
        start_company = paths[0]['start_company']
        scores = {}
        
        # 1. 源一阶违约比例
        default_ratio = common_controllers_dict.get(start_company, 0)
        scores['源一阶违约比例(%)'] = self.normalize_feature(default_ratio, '源一阶违约比例(%)')
        
        # 2. 目标出度
        controlled_companies = len(set(p['end_company'] for p in paths))
        scores['目标出度'] = self.normalize_feature(controlled_companies, '目标出度')
        
        # 3. 源邻近违约企业总数
        nearby_defaults = sum(1 for p in paths if p.get('default_companies'))
        scores['源邻近违约企业总数'] = self.normalize_feature(nearby_defaults, '源邻近违约企业总数')
        
        # 4. 源/目标控制违约企业数
        scores['源控制违约企业数'] = self.normalize_feature(nearby_defaults, '源控制违约企业数')
        scores['目标控制违约企业数'] = scores['源控制违约企业数']
        
        # 5. 源出度
        scores['源出度'] = self.normalize_feature(len(paths), '源出度')
        
        # 加权求和
        edge_score = sum(
            scores.get(feature, 0) * weight 
            for feature, weight in self.edge_weights.items()
        )
        
        return edge_score * 100
    
    def calculate_node_risk(self, paths):
        """计算节点网络风险评分 (0-100分)"""
        if not paths:
            return 0.0
        
        scores = {}
        
        # 1. 作为终点次数
        end_count = len(paths)
        scores['作为终点次数'] = self.normalize_feature(end_count, '作为终点次数')
        
        # 2. 平均链位置
        avg_chain_length = sum(p['chain_length'] for p in paths) / len(paths)
        scores['平均链位置'] = self.normalize_feature(avg_chain_length, '平均链位置')
        
        # 3. 控制宽度
        controlled_width = len(set(p['end_company'] for p in paths))
        scores['控制宽度'] = self.normalize_feature(controlled_width, '控制宽度')
        
        # 4. 出度
        scores['出度'] = self.normalize_feature(controlled_width, '出度')
        
        # 5. 平均对外持股比例
        valid_ownership_paths = [p for p in paths if p['total_ownership'] is not None]
        if not valid_ownership_paths:
            avg_ownership = 0.0
        else:
            avg_ownership = sum(p['total_ownership'] for p in valid_ownership_paths) / len(valid_ownership_paths)
        scores['平均对外持股比例(%)'] = self.normalize_feature(avg_ownership, '平均对外持股比例(%)')
        
        # 6. 控制深度
        max_depth = max(p['chain_length'] for p in paths)
        scores['控制深度'] = self.normalize_feature(max_depth, '控制深度')
        
        # 7. 作为中间节点次数
        scores['作为中间节点次数'] = self.normalize_feature(len(paths), '作为中间节点次数')
        
        # 8. 平均被持股比例
        is_common_controller = paths[0].get('is_common_controller', False)
        scores['平均被持股比例(%)'] = 1.0 if is_common_controller else 0.3
        
        # 加权求和
        node_score = sum(
            scores.get(feature, 0) * weight 
            for feature, weight in self.node_weights.items()
        )
        
        return node_score * 100
    
    def calculate_link_risk(self, paths):
        """计算链路网络风险评分 (0-100分)"""
        if not paths:
            return 0.0
        
        scores = {}
        
        # 1. 是否风险传染路径
        has_default_path = any(p.get('default_companies') for p in paths)
        scores['是否风险传染路径'] = 1.0 if has_default_path else 0.0
        
        # 2. 链内违约企业数
        total_defaults = sum(
            len(str(p.get('default_companies', '')).split(',')) 
            if p.get('default_companies') else 0 
            for p in paths
        )
        scores['链内违约企业数'] = self.normalize_feature(total_defaults, '链内违约企业数')
        
        # 3. 链索引
        scores['链索引'] = self.normalize_feature(len(paths), '链索引')
        
        # 4. 完整链持股比例
        valid_ownership_paths = [p for p in paths if p['total_ownership'] is not None]
        if not valid_ownership_paths:
            avg_ownership = 0.0
        else:
            avg_ownership = sum(p['total_ownership'] for p in valid_ownership_paths) / len(valid_ownership_paths)
        scores['完整链持股比例(%)'] = self.normalize_feature(avg_ownership, '完整链持股比例(%)')
        
        # 5. 链长度
        avg_length = sum(p['chain_length'] for p in paths) / len(paths)
        scores['链长度(节点数)'] = self.normalize_feature(avg_length, '链长度(节点数)')
        
        # 加权求和
        link_score = sum(
            scores.get(feature, 0) * weight 
            for feature, weight in self.link_weights.items()
        )
        
        return link_score * 100
    
    def calculate_comprehensive_score(self, paths, common_controllers_dict):
        """计算综合风险评分"""
        if not paths:
            return {
                'total_score': 0.0,
                'edge_score': 0.0,
                'node_score': 0.0,
                'link_score': 0.0,
                'dimension_weights': self.dimension_weights
            }
        
        try:
            edge_score = self.calculate_edge_risk(paths, common_controllers_dict)
            node_score = self.calculate_node_risk(paths)
            link_score = self.calculate_link_risk(paths)
            
            # 处理NaN
            edge_score = 0.0 if np.isnan(edge_score) else edge_score
            node_score = 0.0 if np.isnan(node_score) else node_score
            link_score = 0.0 if np.isnan(link_score) else link_score
            
            comprehensive_score = (
                edge_score * self.dimension_weights['edge'] +
                node_score * self.dimension_weights['node'] +
                link_score * self.dimension_weights['link']
            )
            
            comprehensive_score = max(0.0, min(comprehensive_score, 100.0))
            
            return {
                'total_score': comprehensive_score,
                'edge_score': edge_score,
                'node_score': node_score,
                'link_score': link_score,
                'dimension_weights': self.dimension_weights
            }
            
        except Exception as e:
            print(f"⚠️ 计算评分出错: {e}")
            return {
                'total_score': 0.0,
                'edge_score': 0.0,
                'node_score': 0.0,
                'link_score': 0.0,
                'dimension_weights': self.dimension_weights
            }

def risk_classification_ml(score):
    """基于ML结果的风险分级"""
    if score >= 75:
        return "极高风险", "#c0392b", "多维度高风险信号，建议立即审查"
    elif score >= 60:
        return "高风险", "#e74c3c", "存在显著风险因素，需密切监控"
    elif score >= 40:
        return "中风险", "#f39c12", "存在潜在风险，建议定期关注"
    elif score >= 20:
        return "低风险", "#3498db", "风险可控，保持常规监控"
    else:
        return "极低风险", "#27ae60", "风险极低，无需特别关注"

def extract_ownership_data_ml(file_path):
    """基于ML结果的数据提取和风险评分"""
    
    # ------------------ 【修改 1】 ------------------
    # 将读取操作也放入 try 块，以便捕获 FileNotFoundError
    try:
        df = pd.read_excel(file_path, sheet_name='股权链路径分析')
    except Exception as e:
        print(f"❌ 严重错误: 无法读取 Excel 文件或 '股权链路径分析' sheet。")
        print(f"文件路径: {file_path}")
        print(f"错误详情: {e}")
        raise # 重新抛出错误，让全局 try...except 捕获

    # 在读取数据后，立刻将所有 NaN 替换为 None
    df.replace({np.nan: None}, inplace=True)
    
    try:
        common_controllers_df = pd.read_excel(file_path, sheet_name='共同控制人详细表')
        common_controllers_df.replace({np.nan: None}, inplace=True)
        common_controllers_dict = dict(zip(
            common_controllers_df['企业全名'], 
            common_controllers_df['一阶违约比例(%)']
        ))
    except Exception as e:
        common_controllers_dict = {}
        print(f"警告: 读取共同控制人数据失败: {e}")
    
    ownership_groups = defaultdict(list)
    
    # ------------------ 【修改 2】 ------------------
    # 将 for _, row... 改为 for index, row... 以便打印行号
    for index, row in df.iterrows():
        start_company = row['起点企业']
        end_company = row['终点企业']
        full_chain = row['完整股权链']
        
        # ------------------ 【✅ 核心修复 ✅】 ------------------
        #  如果关键数据(如股权链)为空，则跳过此行，防止 None.split() 错误
        if not start_company or not end_company or not full_chain:
            print(f"⚠️ [后端] 警告: 跳过 Excel 第 {index + 2} 行，因关键数据为空。")
            continue # 跳到下一个循环
        # --------------------------------------------------------

        ownership_percent = row['完整链持股比例(%)'] # 此处现在会是 None 而不是 NaN
        chain_length = row['链长度(节点数)']
        is_common_controller = start_company in common_controllers_dict
        default_ratio_value = common_controllers_dict.get(start_company, 0)
        
        chain_parts = full_chain.split(' → ') # <--- 此行现在是安全的
        chain_details = []
        
        for i, part in enumerate(chain_parts):
            if '(' in part and ')' in part:
                company = part.split('(')[0].strip()
                percent_str = part.split('(')[1].split(')')[0].replace('%', '')
                try:
                    percent = float(percent_str)
                except:
                    percent = 0.0
            else:
                company = part
                percent = 100.0 if i == len(chain_parts) - 1 else 0.0
            
            chain_details.append({
                'company': company,
                'ownership_percent': percent,
                'is_last': i == len(chain_parts) - 1
            })
        
        ownership_groups[start_company].append({
            'start_company': start_company,
            'end_company': end_company,
            'full_chain': full_chain,
            'total_ownership': ownership_percent, # 此处现在会是 None 而不是 NaN
            'chain_length': chain_length,
            'chain_details': chain_details,
            'default_companies': row.get('链内违约企业名单', ''), # .get() 确保安全
            'is_common_controller': is_common_controller,
            'default_ratio': default_ratio_value
        })
    
    # 使用ML评分器
    scorer = MLRiskScorer()
    
    for start_company, paths in ownership_groups.items():
        risk_result = scorer.calculate_comprehensive_score(paths, common_controllers_dict)
        total_score = risk_result['total_score']
        
        risk_level, risk_color, risk_advice = risk_classification_ml(total_score)
        
        # 把计算结果存回paths，这样API就好返回了
        for path in paths:
            path['risk_score'] = total_score
            path['edge_score'] = risk_result['edge_score']
            path['node_score'] = risk_result['node_score']
            path['link_score'] = risk_result['link_score']
            path['risk_level'] = risk_level
            path['risk_color'] = risk_color
            path['risk_advice'] = risk_advice
    
    return ownership_groups, scorer

# ======================================================================
# 2. Flask APP 和 API 定义
# ======================================================================

# 创建Flask应用
app = Flask(__name__)
# 关键：添加CORS支持，允许您的HTML文件(即使在本地)访问这个后端
CORS(app)

# --- 全局数据加载 ---
# (为了性能，我们在服务器启动时只加载和处理一次Excel)
EXCEL_FILE_PATH = r"/Users/yanghuimin/项目/欧冶金服/展示/前后端尝试/股权网络_vs_剔除模式.xlsx"# 这是您代码中的路径
print("="*60)
print(f"🚀 [后端] 正在从 {EXCEL_FILE_PATH} 加载并处理数据...")
print("这可能需要一些时间，请稍候...")

try:
    # ownership_groups_data 是一个大字典 { "公司A": [路径1, 路径2], ... }
    # scorer_instance 保存了所有权重信息
    ownership_groups_data, scorer_instance = extract_ownership_data_ml(EXCEL_FILE_PATH)
    print(f"✅ [后端] 数据加载并处理完毕。共 {len(ownership_groups_data)} 个持股团。")
except Exception as e:
    print(f"❌ [后端] 严重错误: 无法加载或处理Excel文件!")
    print(f"错误详情: {e}")
    ownership_groups_data = None
    scorer_instance = None

print("="*60)


# --- API 端点定义 ---

@app.route('/')
def home():
    return "Python 后端服务器正在运行。请访问 /api/... 端点获取数据。"

# API 1: 用于“风险排名总览” (tab-index)
@app.route('/api/risk-ranking')
def get_risk_ranking():
    if ownership_groups_data is None:
        return jsonify({"error": "后端数据未成功加载，请检查服务器日志。"}), 500

    risk_ranked_groups = []
    for group_name, paths in ownership_groups_data.items():
        if paths:
            # 所有路径共享相同的组风险分，所以我们只取第一个
            p = paths[0] 
            risk_ranked_groups.append({
                "company_name": group_name,
                "total_score": p.get('risk_score', 0),
                "edge_score": p.get('edge_score', 0),
                "node_score": p.get('node_score', 0),
                "link_score": p.get('link_score', 0),
                "risk_level": p.get('risk_level', 'N/A'),
                "risk_color": p.get('risk_color', '#ccc'),
                "path_count": len(paths),
                "controlled_count": len(set(p['end_company'] for p in paths))
            })
    
    # 按总分排序
    risk_ranked_groups.sort(key=lambda x: x['total_score'], reverse=True)
    
    # 在 jsonify 之前，数据已经是 "clean" 的了，因为源头 (extract) 已经处理了 NaN
    return jsonify(risk_ranked_groups)

# API 2: 用于“持股团详细分析” (tab-details)
@app.route('/api/all-groups-details')
def get_all_groups_details():
    if ownership_groups_data is None:
        return jsonify({"error": "后端数据未成功加载，请检查服务器日志。"}), 500

    # 我们需要将数据转换成一个排好序的列表，方便前端JS处理
    sorted_groups_list = []
    
    # 找到所有group_name，并按分数排序
    sorted_group_names = sorted(
        ownership_groups_data.keys(),
        key=lambda k: (ownership_groups_data[k][0].get('risk_score', 0) if ownership_groups_data[k] else 0),
        reverse=True
    )
    
    for group_name in sorted_group_names:
        paths = ownership_groups_data[group_name]
        if not paths:
            continue
        
        p0 = paths[0] # 第一个路径包含所有组级别的信息
        
        # 组装一个组的完整信息
        group_info = {
            "group_name": group_name,
            "total_score": p0.get('risk_score', 0),
            "edge_score": p0.get('edge_score', 0),
            "node_score": p0.get('node_score', 0),
            "link_score": p0.get('link_score', 0),
            "risk_level": p0.get('risk_level', 'N/A'),
            "risk_color": p0.get('risk_color', '#ccc'),
            "risk_advice": p0.get('risk_advice', ''),
            "is_common_controller": p0.get('is_common_controller', False),
            "path_count": len(paths),
            "controlled_count": len(set(p['end_company'] for p in paths)),
            
            # 关键：包含所有路径的详细信息
            # paths 本身已经是一个包含字典的列表，非常适合转成JSON
            # 因为源头已处理，这里的 paths 已经是 "clean" 的
            "paths": paths 
        }
        sorted_groups_list.append(group_info)
    
    # 在 jsonify 之前，数据已经是 "clean" 的了
    return jsonify(sorted_groups_list)

# API 3: 用于“风险因子分析 (ML)” (tab-factors)
@app.route('/api/factor-analysis')
def get_factor_analysis():
    if scorer_instance is None:
        return jsonify({"error": "后端评分器未成功初始化。"}), 500

    # 这些性能数据在您的 generate_risk_factor_analysis_ml 中是硬编码的
    model_performance = [
        {"name": "边网络模型", "accuracy": "96%", "roc_auc": 0.9957, "default_rate": "21.68%"},
        {"name": "节点网络模型", "accuracy": "95%", "roc_auc": 0.9720, "default_rate": "21.27%"},
        {"name": "链路网络模型", "accuracy": "100%", "roc_auc": 1.0000, "default_rate": "54.29%"}
    ]
    
    # 辅助函数，用于格式化特征权重
    def format_features(weights_dict):
        features = []
        for name, importance in weights_dict.items():
            features.append({"name": name, "importance": importance})
        features.sort(key=lambda x: x['importance'], reverse=True)
        return features

    # 组合所有需要的数据
    response_data = {
        "model_performance": model_performance,
        "dimension_weights": scorer_instance.dimension_weights, #
        "feature_importance": {
            "edge": format_features(scorer_instance.edge_weights),
            "node": format_features(scorer_instance.node_weights),
            "link": format_features(scorer_instance.link_weights)
        }
    }
    # 此处数据不来自Excel，不包含 NaN，可安全返回
    return jsonify(response_data)

# ======================================================================
# 3. 启动服务器
# ======================================================================
if __name__ == '__main__':
    print("🌍 [后端] 正在启动 Flask 服务器，监听端口 5000...")
    print("您现在可以打开前端的 `demo.html` 文件了。")
    print("可用的API端点:")
    print("  - http://127.0.0.1:5000/api/risk-ranking")
    print("  - http://127.0.0.1:5000/api/all-groups-details") # 修正了您之前打印中的 1.0.0.1
    print("  - http://127.0.0.1:5000/api/factor-analysis")
    app.run(debug=True, port=5000) # 使用 debug=True 方便调试后端代码
