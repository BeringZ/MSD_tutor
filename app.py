#!/usr/bin/env python3
"""
预诊AI系统 - Web版
基于原有的play.py命令行系统改造为Web界面
优化版本：确保Web版准确反映play.py中的算法
"""

import os
import json
import uuid
from flask import Flask, render_template, request, jsonify, session
from datetime import datetime
import sys

# 将当前目录添加到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入改造后的预诊AI模块
try:
    from play import PreDiagnosisAI
    print("✅ 成功导入PreDiagnosisAI模块")
except ImportError as e:
    print(f"❌ 导入模块失败: {e}")
    print("请确保play.py文件存在")
    sys.exit(1)

app = Flask(__name__)
app.secret_key = os.urandom(24)  # 用于session管理
app.config['SESSION_TYPE'] = 'filesystem'

# 存储用户诊断会话的字典
user_sessions = {}

# 全局预加载的AI实例（提升性能）
_global_ai_instance = None

def get_preloaded_ai_instance():
    """获取预加载的AI实例，避免重复加载数据"""
    global _global_ai_instance
    if _global_ai_instance is None:
        print("🔄 预加载AI实例数据...")
        _global_ai_instance = PreDiagnosisAI()
        print("✅ AI实例数据预加载完成")
    return _global_ai_instance

class DiagnosisSession:
    """诊断会话管理类 - 优化版本"""
    
    def __init__(self, session_id, user_input):
        self.session_id = session_id
        # 使用预加载的AI实例作为模板，创建独立的实例
        template_ai = get_preloaded_ai_instance()
        
        # 创建独立的AI实例，复制必要的数据
        self.ai = PreDiagnosisAI()
        
        # 复制预加载的数据（避免重复加载）
        self.ai.symptoms_list = template_ai.symptoms_list
        self.ai.disease_data = template_ai.disease_data
        self.ai.medical_advice_data = template_ai.medical_advice_data
        self.ai.symptom_synonyms = template_ai.symptom_synonyms
        self.ai.symptom_explanations = template_ai.symptom_explanations
        self.ai.symptom_weights = template_ai.symptom_weights
        
        # 初始化会话状态
        self.user_input = user_input
        self.diagnosis_complete = False
        self.results = None
        self.current_question = None
        self.created_at = datetime.now()
        self.updated_at = datetime.now()
        
        # 初始化诊断流程
        self._initialize_diagnosis()
    
    def _initialize_diagnosis(self):
        """初始化诊断流程 - 使用play.py的准确算法"""
        print(f"🔍 初始化诊断会话 {self.session_id}")
        print(f"📝 用户输入: {self.user_input}")
        
        # 使用play.py的准确症状提取方法
        symptoms = self.ai.extract_symptoms_enhanced(self.user_input)
        if not symptoms:
            self.diagnosis_complete = True
            self.results = {
                'status': 'error',
                'message': '未识别到明确症状，请更详细地描述您的不适。'
            }
            return
        
        # 设置AI实例的症状状态（与play.py保持一致）
        self.ai.confirmed_symptoms = symptoms.copy()
        self.ai.denied_symptoms = []
        self.ai.current_symptoms = symptoms.copy()
        
        print(f"✅ 初始确认症状: {self.ai.confirmed_symptoms}")
        
        # 查找可能的疾病（使用play.py的准确算法）
        self.ai.potential_diseases = self.ai.find_diseases_by_symptoms()
        
        if not self.ai.potential_diseases:
            self.diagnosis_complete = True
            self.results = {
                'status': 'result',
                'top_diseases': [],
                'message': '根据您描述的症状，暂时没有找到匹配的疾病。'
            }
            return
        
        # 生成第一个问题
        self._generate_next_question()
    
    def _generate_next_question(self):
        """生成下一个问题 - 使用play.py的准确算法"""
        if self.diagnosis_complete:
            return
        
        # 检查是否所有疾病症状都一样
        if len(self.ai.potential_diseases) <= 1:
            self._finalize_diagnosis()
            return
        
        # 使用play.py的准确算法找出可区分的症状
        question_symptom = self.ai.find_common_symptom(self.ai.potential_diseases)
        
        if not question_symptom:
            print("⚠️ 没有找到可区分的症状，无法进一步缩小范围")
            self._finalize_diagnosis()
            return
        
        # 生成问题（使用play.py的准确提问方法）
        question = self.ai.ask_symptom_question(question_symptom)
        
        self.current_question = {
            'symptom': question_symptom,
            'question': question,
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"❓ 生成问题: {question}")
    
    def answer_question(self, symptom, answer):
        """回答当前问题 - 使用play.py的准确算法"""
        if self.diagnosis_complete:
            return {
                'status': 'error',
                'message': '诊断已完成，无法回答问题'
            }
        
        if not self.current_question or self.current_question['symptom'] != symptom:
            return {
                'status': 'error',
                'message': '无效的问题或症状'
            }
        
        print(f"📝 用户回答: 症状'{symptom}' - 回答: {answer}")
        
        # 解析回答（使用play.py的准确解析方法）
        if answer == 'yes':
            has_symptom = True
        elif answer == 'no':
            has_symptom = False
        elif answer == 'skip':
            # 跳过问题，不更新症状列表（与play.py保持一致）
            self._generate_next_question()
            if self.diagnosis_complete:
                return self.get_results()
            else:
                return {
                    'status': 'question',
                    'symptom': self.current_question['symptom'],
                    'question': self.current_question['question'],
                    'confirmed_symptoms': self.ai.confirmed_symptoms,
                    'denied_symptoms': self.ai.denied_symptoms,
                    'session_id': self.session_id
                }
        else:
            # 尝试使用play.py的parse_user_response方法
            try:
                has_symptom = self.ai.parse_user_response(answer)
                print(f"📌 使用play.py解析结果: {'有' if has_symptom else '没有'}该症状")
            except:
                return {
                    'status': 'error',
                    'message': '无效的回答格式，请回答：是/有/yes 或 否/没有/no'
                }
        
        # 使用play.py的准确算法筛选疾病
        self.ai.potential_diseases = self.ai.filter_diseases_by_symptom(
            self.ai.potential_diseases, symptom, has_symptom
        )
        
        if not self.ai.potential_diseases:
            self._finalize_diagnosis()
            return self.get_results()
        
        # 生成下一个问题
        self._generate_next_question()
        
        if self.diagnosis_complete:
            return self.get_results()
        else:
            return {
                'status': 'question',
                'symptom': self.current_question['symptom'],
                'question': self.current_question['question'],
                'confirmed_symptoms': self.ai.confirmed_symptoms,
                'denied_symptoms': self.ai.denied_symptoms,
                'session_id': self.session_id
            }
    
    def _finalize_diagnosis(self):
        """完成诊断并生成结果 - 使用play.py的准确算法"""
        self.diagnosis_complete = True
        
        if not self.ai.potential_diseases:
            self.results = {
                'status': 'result',
                'top_diseases': [],
                'message': '未找到匹配的疾病'
            }
            return
        
        # 获取前10个疾病
        top_diseases = self.ai.potential_diseases[:10]
        
        # 为每个疾病添加就诊建议（使用play.py的准确方法）
        for disease in top_diseases:
            dept, advice = self.ai.get_medical_advice_from_excel(disease['疾病名称'])
            disease['department'] = dept
            disease['advice'] = advice
            disease['match_percentage'] = disease['匹配度']
            disease['disease_name'] = disease['疾病名称']
            disease['matched_symptoms'] = disease['匹配症状']
            disease['remaining_symptoms'] = disease['剩余症状']
        
        self.results = {
            'status': 'result',
            'top_diseases': top_diseases,
            'confirmed_symptoms': self.ai.confirmed_symptoms,
            'denied_symptoms': self.ai.denied_symptoms,
            'total_diseases_found': len(self.ai.potential_diseases),
            'message': f'诊断完成，找到{len(self.ai.potential_diseases)}种可能疾病'
        }
        
        print(f"✅ 诊断完成: 找到{len(self.ai.potential_diseases)}种可能疾病")
    
    def get_results(self):
        """获取诊断结果"""
        if not self.diagnosis_complete:
            return {
                'status': 'error',
                'message': '诊断尚未完成'
            }
        
        return self.results
    
    def get_status(self):
        """获取会话状态"""
        return {
            'session_id': self.session_id,
            'diagnosis_complete': self.diagnosis_complete,
            'confirmed_symptoms': self.ai.confirmed_symptoms,
            'denied_symptoms': self.ai.denied_symptoms,
            'current_question': self.current_question,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat()
        }

@app.route('/')
def index():
    """主页面"""
    return render_template('index.html')

@app.route('/start_diagnosis', methods=['POST'])
def start_diagnosis():
    """开始新的诊断会话"""
    try:
        data = request.json
        if not data or 'symptoms' not in data:
            return jsonify({
                'status': 'error',
                'message': '缺少症状数据'
            }), 400
        
        # 将症状列表合并为字符串（模拟用户输入）
        user_input = '，'.join(data['symptoms'])
        
        # 创建新的会话ID
        session_id = str(uuid.uuid4())
        
        # 创建诊断会话
        diagnosis_session = DiagnosisSession(session_id, user_input)
        user_sessions[session_id] = diagnosis_session
        
        # 存储会话ID到Flask session
        session['diagnosis_session_id'] = session_id
        
        # 返回初始响应
        if diagnosis_session.diagnosis_complete:
            return jsonify(diagnosis_session.get_results())
        else:
            return jsonify({
                'status': 'question',
                'symptom': diagnosis_session.current_question['symptom'],
                'question': diagnosis_session.current_question['question'],
                'confirmed_symptoms': diagnosis_session.ai.confirmed_symptoms,
                'denied_symptoms': diagnosis_session.ai.denied_symptoms,
                'session_id': session_id
            })
    
    except Exception as e:
        print(f"❌ 启动诊断失败: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'启动诊断失败: {str(e)}'
        }), 500

@app.route('/answer_question', methods=['POST'])
def answer_question():
    """回答诊断问题"""
    try:
        data = request.json
        if not data or 'symptom' not in data or 'answer' not in data:
            return jsonify({
                'status': 'error',
                'message': '缺少必要参数'
            }), 400
        
        symptom = data['symptom']
        answer = data['answer']
        
        # 获取会话ID
        session_id = session.get('diagnosis_session_id')
        if not session_id:
            return jsonify({
                'status': 'error',
                'message': '未找到诊断会话'
            }), 400
        
        # 获取诊断会话
        diagnosis_session = user_sessions.get(session_id)
        if not diagnosis_session:
            return jsonify({
                'status': 'error',
                'message': '诊断会话已过期或不存在'
            }), 404
        
        # 回答问题
        response = diagnosis_session.answer_question(symptom, answer)
        
        # 更新会话时间
        diagnosis_session.updated_at = datetime.now()
        
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ 回答问题失败: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'回答问题失败: {str(e)}'
        }), 500

@app.route('/get_result', methods=['GET'])
def get_result():
    """获取诊断结果"""
    try:
        # 获取会话ID
        session_id = session.get('diagnosis_session_id')
        if not session_id:
            return jsonify({
                'status': 'error',
                'message': '未找到诊断会话'
            }), 400
        
        # 获取诊断会话
        diagnosis_session = user_sessions.get(session_id)
        if not diagnosis_session:
            return jsonify({
                'status': 'error',
                'message': '诊断会话已过期或不存在'
            }), 404
        
        # 获取结果
        results = diagnosis_session.get_results()
        
        return jsonify(results)
    
    except Exception as e:
        print(f"❌ 获取结果失败: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
                'message': f'获取结果失败: {str(e)}'
        }), 500

@app.route('/session_status', methods=['GET'])
def session_status():
    """获取会话状态"""
    try:
        # 获取会话ID
        session_id = session.get('diagnosis_session_id')
        if not session_id:
            return jsonify({
                'status': 'error',
                'message': '未找到诊断会话'
            }), 400
        
        # 获取诊断会话
        diagnosis_session = user_sessions.get(session_id)
        if not diagnosis_session:
            return jsonify({
                'status': 'error',
                'message': '诊断会话已过期或不存在'
            }), 404
        
        return jsonify(diagnosis_session.get_status())
    
    except Exception as e:
        print(f"❌ 获取会话状态失败: {e}")
        return jsonify({
            'status': 'error',
            'message': f'获取会话状态失败: {str(e)}'
        }), 500

@app.route('/clear_session', methods=['POST'])
def clear_session():
    """清除当前会话"""
    try:
        session_id = session.get('diagnosis_session_id')
        if session_id and session_id in user_sessions:
            del user_sessions[session_id]
        
        session.pop('diagnosis_session_id', None)
        
        return jsonify({
            'status': 'success',
            'message': '会话已清除'
        })
    
    except Exception as e:
        print(f"❌ 清除会话失败: {e}")
        return jsonify({
            'status': 'error',
            'message': f'清除会话失败: {str(e)}'
        }), 500

if __name__ == '__main__':
    print("=" * 70)
    print("🤖 预诊AI系统 - Web版 (优化版本)")
    print("=" * 70)
    print("正在启动Flask应用...")
    print(f"📁 工作目录: {os.getcwd()}")
    print(f"📁 模板目录: {os.path.join(os.getcwd(), 'templates')}")
    print("🌐 访问地址: http://127.0.0.1:5001")
    print("=" * 70)
    
    # 预加载AI实例（提升启动性能）
    get_preloaded_ai_instance()
    
    app.run(debug=True, host='0.0.0.0', port=5001)
