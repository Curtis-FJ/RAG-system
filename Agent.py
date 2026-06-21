import copy
import json
import time
import traceback

from typing import Dict, List, Any
from Monitor import SecurityMonitor
from Querier import ViolationQuerier
from RAG import SecurityRuleRetriever
from agent.config import AgentConfig
from agent.perception import PerceptionModule
from agent.decision import DecisionModule
from agent.tools import ToolExecutor
from agent.memory import MemoryModule
from agent.alert_sender import AlertSender
from agent.utils import load_rules_from_json


class SecurityAgent:
    """安防巡检Agent - ReAct推理循环模式"""
    
    def __init__(self, config: AgentConfig):
        """
        初始化安防巡检Agent
        
        Args:
            config: Agent统一配置对象
        """
        self.config = config
        
        print("🤖 初始化感知模块...")
        self.perception = PerceptionModule(config)
        
        print("🤖 初始化决策模块...")
        self.decision = DecisionModule(
            api_key=config.api_key,
            base_url=config.base_url,
            model=config.decision_model,
            think_system_prompt=config.think_system_prompt,
            reflect_system_prompt=config.reflect_system_prompt,
            think_max_retries=config.think_max_retries,
            reflect_max_retries=config.reflect_parse_max_retries
        )
        
        print("🤖 初始化共享规则检索器...")
        self.retriever = SecurityRuleRetriever(
            api_key=config.api_key,
            base_url=config.base_url,
            db_path=config.rules_db_path,
            collection_name=config.rag_collection_name,
            embedding_model=config.embedding_model,
            embedding_batch_size=config.embedding_batch_size,
            embedding_cache_file=config.embedding_cache_file,
            max_retries=config.max_retries
        )
        
        rules = load_rules_from_json(config.rules_json_path, format_type='monitor')
        if rules:
            self.retriever.add_rules(rules)
            print(f"✅ 规则库初始化完成，共 {self.retriever.get_rule_count()} 条规则")
        
        print("🤖 初始化执行模块...")
        monitor_config = config.to_monitor_config()
        self.monitor = SecurityMonitor(monitor_config, retriever=self.retriever)
        
        querier_config = config.to_querier_config()
        self.querier = ViolationQuerier(querier_config, retriever=self.retriever)
        
        self.alert_sender = AlertSender(config)
        self.executor = ToolExecutor(
            monitor=self.monitor,
            querier=self.querier,
            alert_sender=self.alert_sender,
            camera_list=config.camera_list,
            results_output_dir=config.results_path
        )
        
        print("🤖 初始化记忆模块...")
        self.memory = MemoryModule(config.memory_db_path)
        
        print("✅ Agent 初始化完成 (ReAct模式)")
    
    def run(self):
        """主循环 - ReAct推理模式"""
        print("\n" + "="*60)
        print("🚀 Agent智能巡检系统启动 (ReAct推理模式)")
        print("="*60 + "\n")
        
        while True:
            cycle_start = time.strftime('%Y-%m-%d %H:%M:%S')
            cycle_id = f"cycle_{int(time.time())}"
            
            try:
                print(f"\n[{cycle_start}] === 开始巡检周期 ===")
                
                perception_data = self._perceive()
                
                results, interval = self._run_react_cycle(perception_data)
                
                self._process_results(results)
                
                self._update_memory(results)
                
                violations_found = sum(1 for r in results if r.get('tool') == 'analyze_image' and self._is_violation(r.get('result', {})))
                
                self.memory.save_cycle_record({
                    'cycle_id': cycle_id,
                    'start_time': cycle_start,
                    'end_time': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'status': 'completed',
                    'total_actions': len(results),
                    'violations_found': violations_found
                })
                
                print(f"\n⏳ 等待 {interval} 秒后进行下次巡检...")
                time.sleep(interval)
                
            except KeyboardInterrupt:
                print("\n\n⚠️ 用户中断，Agent 停止运行")
                break
            except Exception as e:
                print(f"❌ Agent运行错误：{e}")
                traceback.print_exc()
                
                self.memory.save_cycle_record({
                    'cycle_id': cycle_id,
                    'start_time': cycle_start,
                    'end_time': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'status': 'failed',
                    'error': str(e)
                })
                
                print("⏳ 60秒后尝试恢复...")
                time.sleep(60)
    
    def _run_react_cycle(self, perception_data: Dict[str, Any]) -> tuple:
        """
        执行ReAct推理循环
        
        Args:
            perception_data: 初始感知数据
            
        Returns:
            (执行结果列表, 巡检间隔秒数)
        """
        observation_history = []
        results = []
        interval = self.config.default_interval
        checked_cameras = []
        dynamic_reflections = []
        
        db_reflections = self.memory.get_recent_reflections(
            self.config.reflection_memory_hours, limit=self.config.reflection_query_limit
        )
        
        for step in range(1, self.config.max_react_steps + 1):
            print(f"\n{'-'*40}")
            print(f"🔄 ReAct 步骤 {step}/{self.config.max_react_steps}")
            
            if step == 1:
                current_perception = perception_data
            else:
                current_perception = self._update_perception(perception_data, checked_cameras)
            
            all_reflections = db_reflections + dynamic_reflections
            
            try:
                think_result = self.decision.think(
                    perception_data=current_perception,
                    observation_history=observation_history,
                    reflection_history=all_reflections[-5:]
                )
            except Exception as e:
                print(f"❌ 推理异常：{e}")
                break
            
            thought = think_result.get('thought', '')
            actions = think_result.get('actions', [])
            
            print(f"💭 思考：{thought}")
            
            if not actions:
                print(f"⚠️ 未规划任何行动，跳过此步骤")
                continue
            
            print(f"🎯 规划 {len(actions)} 个行动")
            
            should_finish = False
            for action_idx, action in enumerate(actions):
                tool_name = action.get('tool', '')
                params = action.get('params', {})
                
                print(f"  [{action_idx+1}/{len(actions)}] {tool_name}({json.dumps(params, ensure_ascii=False) if params else ''})")
                
                if tool_name == 'finish':
                    summary = params.get('summary', '巡检完成')
                    interval = params.get('interval', self.config.default_interval)
                    try:
                        interval = int(interval)
                        interval = max(30, min(interval, 3600))
                    except (TypeError, ValueError):
                        interval = self.config.default_interval
                    print(f"\n✅ 巡检完成：{summary}")
                    print(f"下次间隔：{interval}秒")
                    should_finish = True
                    break
                
                exec_result = self._execute_with_reflection(
                    tool_name, params, step, dynamic_reflections
                )
                
                if exec_result and not exec_result.get('error'):
                    processing_time = time.strftime("%Y-%m-%d %H:%M:%S")
                    event_time = self._extract_event_time(exec_result)
                    
                    results.append({
                        'tool': tool_name,
                        'params': params,
                        'result': exec_result,
                        'processing_time': processing_time,
                        'event_time': event_time
                    })
                    
                    if tool_name == 'analyze_image' and params.get('camera_id'):
                        camera_id = params.get('camera_id')
                        if camera_id not in checked_cameras:
                            checked_cameras.append(camera_id)
                        self._save_immediate_memory(tool_name, params, exec_result, processing_time, event_time)
                    
                    result_summary = self._summarize_result(exec_result, params)
                    observation_history.append({
                        'tool': tool_name,
                        'params': params,
                        'result_summary': result_summary
                    })
                    
                    print(f"👀 观察：{result_summary}")
            
            if should_finish:
                break
            
            if step == self.config.max_react_steps:
                print(f"\n⚠️ 达到最大步数限制({self.config.max_react_steps})，强制结束本轮巡检")
        
        return results, interval
    
    def _execute_with_reflection(self, tool_name: str, params: Dict[str, Any],
                                  step: int, dynamic_reflections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        执行工具并在失败时反思重试
        
        Args:
            tool_name: 工具名称
            params: 工具参数
            step: 当前步骤号
            dynamic_reflections: 动态反思列表（用于实时更新）
            
        Returns:
            执行结果字典，所有重试均失败则返回None
        """ 
        result = self.executor.execute(tool_name, params)
        
        if not result.get('error'):
            return result
        
        error_type = result.get('error_type', 'unknown')
        error_message = result.get('error_message', str(result.get('error', '未知错误')))
        print(f"❌ 执行失败 [{error_type}]：{error_message}")
        
        for retry in range(1, self.config.execution_reflect_max_retries + 1):
            print(f"\n🔄 反思重试 {retry}/{self.config.execution_reflect_max_retries}")
            
            try:
                reflection = self.decision.reflect(
                    action_result=result,
                    action_info={'tool': tool_name, 'params': params}
                )
            except Exception as e:
                print(f"❌ 反思异常：{e}")
                break
            
            conclusion = reflection.get('conclusion', '')
            needs_retry = reflection.get('needs_retry', False)
            suggested_action = reflection.get('suggested_action')
            insight = reflection.get('insight', '')
            
            print(f"🔍 反思结论：{conclusion}")
            
            if insight:
                print(f"💡 经验：{insight}")
                reflection_record = {
                    'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                    'context': f"步骤{step}执行{tool_name}失败",
                    'thought': conclusion,
                    'conclusion': insight,
                    'action_taken': 'retry' if needs_retry else 'skip'
                }
                self.memory.save_reflection(reflection_record)
                dynamic_reflections.append({
                    'conclusion': insight,
                    'context': f"步骤{step}执行{tool_name}失败"
                })
            
            if not needs_retry:
                print(f"⏭️ 反思建议跳过重试")
                return result
            
            if suggested_action:
                retry_tool = suggested_action.get('tool', tool_name)
                retry_params = suggested_action.get('params', params)
                print(f"🔧 调整行动：{retry_tool}({json.dumps(retry_params, ensure_ascii=False)})")
                result = self.executor.execute(retry_tool, retry_params)
                
                if not result.get('error'):
                    print(f"✅ 重试成功")
                    return result
                print(f"❌ 重试仍失败：{result.get('error_message', result.get('error', '未知错误'))}")
            else:
                print(f"⚠️ 无建议修正行动，使用原参数重试")
                result = self.executor.execute(tool_name, params)
                
                if not result.get('error'):
                    print(f"✅ 重试成功")
                    return result
                print(f"❌ 重试仍失败：{result.get('error_message', result.get('error', '未知错误'))}")
        
        print(f"⚠️ 达到最大反思重试次数，放弃此操作")
        return result
    
    def _summarize_result(self, result: Dict[str, Any], params: Dict[str, Any] = None) -> str:
        """
        生成结果摘要，用于观察历史
        
        Args:
            result: 执行结果
            params: 工具参数
            
        Returns:
            结果摘要字符串
        """
        if params is None:
            params = {}
        
        if result.get('error'):
            return f"执行失败：{result.get('error_message', result.get('error', '未知错误'))}"
        
        if 'qwen_analysis' in result:
            camera_id = params.get('camera_id', '')
            cam_info = f"摄像头{camera_id}: " if camera_id else ""
            parsed = result.get('qwen_analysis', {}).get('parsed_result', {})
            is_violation = parsed.get('is_violation', False)
            if is_violation:
                v_type = parsed.get('violation_type', '未知违规')
                severity = parsed.get('severity', 'MEDIUM')
                return f"{cam_info}发现违规，{v_type} (严重度：{severity})"
            return f"{cam_info}未发现违规"
        
        if 'violations' in result:
            count = result.get('total_violations', 0)
            return f"查询到{count}条违规记录"
        
        if 'rules' in result:
            count = result.get('total_rules', 0)
            return f"查询到{count}条规则"
        
        if 'report_type' in result:
            return f"报告类型：{result['report_type']}"
        
        if 'rule_id' in result and 'status' in result:
            return f"规则 {result['rule_id']}：{result['status']}"
        
        if 'status' in result:
            return f"状态：{result['status']}"
        
        return "执行成功"
    
    def _perceive(self) -> Dict[str, Any]:
        """感知环境（包含记忆信息）"""
        current_time = self.perception.get_current_time()
        cameras = self.perception.get_camera_list()
        active_rules = self.perception.get_active_rules(current_time)
        
        patrol_stats = self.memory.get_patrol_stats(self.config.memory_stats_hours)
        violation_summary = self.memory.get_violation_summary(self.config.memory_stats_hours)
        
        return {
            "time": current_time,
            "cameras": cameras,
            "active_rules": active_rules,
            "memory": {
                "patrol_stats": patrol_stats,
                "violation_summary": violation_summary
            }
        }
    
    def _update_perception(self, base_perception: Dict[str, Any], checked_cameras: List[str] = None) -> Dict[str, Any]:
        """
        更新感知数据（保留基础信息，更新动态信息）
        
        Args:
            base_perception: 基础感知数据
            checked_cameras: 已检查的摄像头ID列表
            
        Returns:
            更新后的感知数据
        """
        updated = copy.deepcopy(base_perception)
        
        current_time = self.perception.get_current_time()
        updated['time'] = current_time
        
        patrol_stats = self.memory.get_patrol_stats(self.config.memory_stats_hours)
        updated['memory']['patrol_stats'] = patrol_stats
        
        violation_summary = self.memory.get_violation_summary(self.config.memory_stats_hours)
        updated['memory']['violation_summary'] = violation_summary
        
        if checked_cameras:
            updated['checked_cameras'] = checked_cameras
        
        return updated
    
    def _save_analyze_image_record(self, item: Dict[str, Any]) -> bool:
        """保存analyze_image结果到记忆（带去重），返回是否实际保存"""
        camera_id = item['params'].get('camera_id', '')
        event_time = item.get('event_time', '')
        result = item['result']
        is_violation = self._is_violation(result)
        
        if is_violation:
            rule_id = result.get('qwen_analysis', {}).get('parsed_result', {}).get('rule_id', '')
            if isinstance(rule_id, list):
                rule_id = ','.join(str(r) for r in rule_id)
            if self.memory.is_duplicate_record(
                camera_id=camera_id, event_time=event_time,
                rule_id=rule_id, is_violation=True
            ):
                print(f"⏭️ 跳过重复违规记录：摄像头={camera_id}, 时间={event_time}, 规则={rule_id}")
                return False
        else:
            if self.memory.is_duplicate_record(
                camera_id=camera_id, event_time=event_time,
                rule_id='', is_violation=False
            ):
                print(f"⏭️ 跳过重复记录：摄像头={camera_id}, 时间={event_time}")
                return False
        
        self.memory.save_patrol_record({
            'processing_time': item['processing_time'],
            'event_time': event_time,
            'camera_id': camera_id,
            'action': 'analyze_image',
            'result': result,
            'violation_detected': is_violation
        })
        if is_violation:
            print(f"💾 保存违规记录：摄像头={camera_id}, 时间={event_time}, 规则={rule_id}")
        else:
            print(f"💾 保存巡检记录：摄像头={camera_id}, 时间={event_time}")
        return True
    
    def _save_immediate_memory(self, tool_name: str, params: Dict[str, Any], 
                                result: Dict[str, Any], processing_time: str, event_time: str):
        """立即保存analyze_image结果到记忆（用于实时更新感知数据）"""
        self._save_analyze_image_record({
            'tool': tool_name,
            'params': params,
            'result': result,
            'processing_time': processing_time,
            'event_time': event_time
        })
    
    def _extract_event_time(self, result: Dict[str, Any]) -> str:
        """
        从分析结果或查询结果中提取事件时间
        
        Args:
            result: 分析结果或查询结果字典
            
        Returns:
            事件时间字符串
        """
        if 'error' in result:
            return ''
        
        vlm_analysis = result.get('vlm_analysis', {})
        if vlm_analysis:
            return vlm_analysis.get('time', '')
        
        return ''
    
    def _process_results(self, results: List[Dict[str, Any]]):
        """处理执行结果（按工具类型分类处理）"""
        if not results:
            print("\n⚠️ 无执行结果需要处理")
            return
        
        query_results = []
        analysis_results = []
        other_results = []
        
        for item in results:
            tool = item['tool']
            if tool == 'query_violations':
                query_results.append(item)
            elif tool == 'analyze_image':
                analysis_results.append(item)
            else:
                other_results.append(item)
        
        if query_results:
            print(f"\n{'='*50}")
            self._process_query_results(query_results)
            print(f"{'='*50}\n")
        
        if analysis_results:
            print(f"\n{'='*50}")
            self._process_analysis_results(analysis_results)
            print(f"{'='*50}\n")
        
        if other_results:
            print(f"\n{'='*50}")
            self._process_other_results(other_results)
            print(f"{'='*50}\n")
        
        print(f"📊 处理完成：查询 {len(query_results)} 次, 分析 {len(analysis_results)} 次, 其他 {len(other_results)} 次")
    
    def _process_query_results(self, query_results: List[Dict[str, Any]]):
        """处理查询结果（区分查询违规和查询规则）"""
        for item in query_results:
            result = item['result']
            if 'error' in result:
                print(f"❌ 查询失败：{result['error']}")
                continue
            
            query_type = result.get('query_type', 'violation_check')
            query_text = item['params'].get('query_text', '')
            date = item['params'].get('date', '')
            
            if query_type == 'violation_check':
                violations = result.get('violations', [])
                
                if violations:
                    print(f"🔎 查询'{query_text}'")
                    print(f"📋 查询到 {result.get('total_violations', 0)} 条违规记录 (日期：{date})")
                    for v in violations:
                        rule_id = v.get('rule_id', ['未知'])
                        if isinstance(rule_id, list):
                            rule_id = ', '.join(rule_id)
                        time_str = v.get('time', '未知时间')
                        location = v.get('location', '未知地点')
                        description = v.get('description', '')
                        print(f"   - 规则：{rule_id}")
                        print(f"     时间：{time_str}")
                        print(f"     地点：{location}")
                        if description:
                            print(f"     描述：{description}")
                else:
                    print(f"ℹ️  查询日期 {date if date else '今日'} 未检测到「{query_text}」相关违规记录")
            
            elif query_type == 'rule_query':
                rules = result.get('rules', [])
                
                if rules:
                    print(f"🔎 查询'{query_text}'")
                    print(f"📚 查询到 {result.get('total_rules', 0)} 条规则")
                    for rule in rules:
                        rule_id = rule.get('rule_id', '未知')
                        category = rule.get('category', '未知类别')
                        content = rule.get('content', '')
                        print(f"   - 规则ID：{rule_id}")
                        print(f"     类别：{category}")
                        if content:
                            print(f"     内容：{content}")
                else:
                    print(f"ℹ️  未查询到相关规则")
    
    def _process_other_results(self, other_results: List[Dict[str, Any]]):
        """处理其他工具结果（generate_report, check_rules等）"""
        for item in other_results:
            tool = item['tool']
            result = item['result']
            if 'error' in result:
                print(f"❌ {tool}执行失败：{result['error']}")
                continue
            summary = self._summarize_result(result)
            print(f"📋 {tool}：{summary}")
    
    def _process_analysis_results(self, analysis_results: List[Dict[str, Any]]):
        """处理分析结果，发现违规自动发送告警"""
        violation_count = 0
        for item in analysis_results:
            result = item['result']
            event_time = item.get('event_time', '')
            
            if self._is_violation(result):
                violation_count += 1
                self._check_and_send_alert(result, event_time)
        
        if violation_count > 0:
            print(f"📊 分析结果：发现 {violation_count} 个违规，已自动发送告警")
        else:
            print(f"📊 分析结果：未发现违规")
    
    def _is_violation(self, result: Dict[str, Any]) -> bool:
        """判断是否违规"""
        if 'error' in result:
            return False
        
        qwen_result = result.get('qwen_analysis', {})
        if not qwen_result:
            return False
            
        parsed = qwen_result.get('parsed_result', {})
        return parsed.get('is_violation', False)
    
    def _check_and_send_alert(self, result: Dict[str, Any], event_time: str) -> bool:
        """
        发现违规时自动发送告警
        
        Args:
            result: 分析结果
            event_time: 事件时间
            
        Returns:
            是否发送了告警
        """
        qwen_result = result.get('qwen_analysis', {})
        parsed = qwen_result.get('parsed_result', {})
        severity = parsed.get('severity', 'LOW')
        
        violation_type = parsed.get('violation_type', '发现违规')
        rule_id = parsed.get('rule_id', '')
        if isinstance(rule_id, list):
            rule_id = ','.join(str(r) for r in rule_id)
        
        message = f"{violation_type}"
        if rule_id:
            message += f" (规则：{rule_id})"
        
        self.executor.execute('send_alert', {
            'level': severity,
            'message': message,
            'rule_ids': rule_id,
            'event_time': event_time
        })
        return True
    
    def _update_memory(self, results: List[Dict[str, Any]]):
        """更新记忆（保存所有工具执行结果，analyze_image已在执行时实时保存）"""
        for item in results:
            tool = item['tool']
            
            if tool == 'analyze_image':
                continue
            elif tool == 'query_violations':
                self.memory.save_patrol_record({
                    'processing_time': item['processing_time'],
                    'event_time': '',
                    'camera_id': '',
                    'action': tool,
                    'result': {
                        'query_text': item['params'].get('query_text', ''),
                        'total_violations': item['result'].get('total_violations', 0),
                        'query_type': item['result'].get('query_type', 'violation_check')
                    },
                    'violation_detected': False
                })
            elif tool not in ['finish', 'send_alert']:
                self.memory.save_patrol_record({
                    'processing_time': item['processing_time'],
                    'event_time': '',
                    'camera_id': item['params'].get('camera_id', ''),
                    'action': tool,
                    'result': {'status': 'executed'},
                    'violation_detected': False
                })
    
    def stop(self):
        """停止Agent"""
        print("\n🛑 正在停止 Agent...")
        self.memory.close()
        print("✅ Agent 已停止")


def main():
    """Agent主入口"""
    config = AgentConfig()
    agent = SecurityAgent(config)
    
    try:
        agent.run()
    except KeyboardInterrupt:
        print("\n\n👋 Agent 已退出")
    finally:
        agent.stop()


if __name__ == "__main__":
    main()
