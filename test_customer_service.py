import requests
import json
import time
import matplotlib.pyplot as plt
import numpy as np
from colorama import Fore, Style, init
import os

# 初始化colorama
init()

class CustomerServiceTester:
    """智能客服系统测试类"""
    
    def __init__(self):
        self.base_url = "http://127.0.0.1:5000"
        self.test_user_id = "test_user"
        
    def check_server_status(self):
        """检查服务器状态"""
        try:
            status_resp = requests.get(f"{self.base_url}/status")
            if status_resp.status_code == 200:
                status_data = status_resp.json()
                print(f"{Fore.GREEN}服务器状态: {status_data['status']}")
                print(f"当前模式: {status_data['mode']}{Style.RESET_ALL}\n")
                return True
            else:
                print(f"{Fore.RED}无法获取服务器状态！{Style.RESET_ALL}")
                return False
        except Exception as e:
            print(f"{Fore.RED}连接服务器失败: {str(e)}{Style.RESET_ALL}")
            return False
    
    def set_mode(self, mode):
        """设置系统运行模式"""
        try:
            response = requests.post(
                f"{self.base_url}/set_mode",
                json={"mode": mode}
            )
            
            if response.status_code == 200:
                result = response.json()
                if result.get("success", False):
                    print(f"{Fore.GREEN}成功将系统模式切换为: {result.get('current_mode', mode)}{Style.RESET_ALL}")
                    return True
                else:
                    print(f"{Fore.RED}切换模式失败: {result.get('message', '未知错误')}{Style.RESET_ALL}")
                    return False
            else:
                print(f"{Fore.RED}请求失败，状态码: {response.status_code}{Style.RESET_ALL}")
                return False
        except Exception as e:
            print(f"{Fore.RED}设置模式出错: {str(e)}{Style.RESET_ALL}")
            return False
    
    def test_basic_queries(self):
        """测试基本查询功能"""
        print(f"\n{Fore.CYAN}开始基本功能测试...{Style.RESET_ALL}\n")
        
        test_cases = [
            {
                "name": "问候测试",
                "query": "你好"
            },
            {
                "name": "产品查询测试",
                "query": "华为Mate60Pro多少钱"
            },
            {
                "name": "政策查询测试",
                "query": "可以退货吗"
            }
        ]
        
        results = []
        for test_case in test_cases:
            print(f"{Fore.YELLOW}执行{test_case['name']}...{Style.RESET_ALL}")
            try:
                response = requests.post(
                    f"{self.base_url}/chat",
                    json={"user_id": self.test_user_id, "query": test_case["query"]}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"{Fore.CYAN}问题: {test_case['query']}")
                    print(f"回答: {result['answer']}{Style.RESET_ALL}")
                    results.append({
                        "name": test_case["name"],
                        "query": test_case["query"],
                        "answer": result["answer"],
                        "success": True
                    })
                else:
                    print(f"{Fore.RED}请求失败，状态码: {response.status_code}")
                    print(f"错误信息: {response.text}{Style.RESET_ALL}")
                    results.append({
                        "name": test_case["name"],
                        "query": test_case["query"],
                        "error": response.text,
                        "success": False
                    })
            except Exception as e:
                print(f"{Fore.RED}执行查询时出错: {str(e)}{Style.RESET_ALL}")
                results.append({
                    "name": test_case["name"],
                    "query": test_case["query"],
                    "error": str(e),
                    "success": False
                })
            
            print("-" * 80)
        
        return results
    
    def test_product_queries(self):
        """测试产品相关查询"""
        print(f"\n{Fore.CYAN}开始产品查询测试...{Style.RESET_ALL}\n")
        
        test_cases = [
            {
                "name": "规格查询",
                "query": "华为Mate60Pro有什么规格参数"
            },
            {
                "name": "价格查询",
                "query": "小米14 Pro多少钱"
            },
            {
                "name": "电池查询",
                "query": "华为Mate60Pro的电池容量是多少"
            },
            {
                "name": "屏幕查询",
                "query": "小米14 Pro的屏幕参数"
            }
        ]
        
        results = []
        for test_case in test_cases:
            print(f"{Fore.YELLOW}执行{test_case['name']}...{Style.RESET_ALL}")
            try:
                response = requests.post(
                    f"{self.base_url}/chat",
                    json={"user_id": self.test_user_id, "query": test_case["query"]}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"{Fore.CYAN}问题: {test_case['query']}")
                    print(f"回答: {result['answer']}{Style.RESET_ALL}")
                    results.append({
                        "name": test_case["name"],
                        "query": test_case["query"],
                        "answer": result["answer"],
                        "success": True
                    })
                else:
                    print(f"{Fore.RED}请求失败，状态码: {response.status_code}")
                    print(f"错误信息: {response.text}{Style.RESET_ALL}")
                    results.append({
                        "name": test_case["name"],
                        "query": test_case["query"],
                        "error": response.text,
                        "success": False
                    })
            except Exception as e:
                print(f"{Fore.RED}执行查询时出错: {str(e)}{Style.RESET_ALL}")
                results.append({
                    "name": test_case["name"],
                    "query": test_case["query"],
                    "error": str(e),
                    "success": False
                })
            
            print("-" * 80)
        
        return results
    
    def test_policy_queries(self):
        """测试政策相关查询"""
        print(f"\n{Fore.CYAN}开始政策查询测试...{Style.RESET_ALL}\n")
        
        test_cases = [
            {
                "name": "发货政策",
                "query": "什么时候发货"
            },
            {
                "name": "退货政策",
                "query": "可以退货吗"
            },
            {
                "name": "售后政策",
                "query": "售后服务怎么样"
            },
            {
                "name": "保修政策",
                "query": "保修多久"
            }
        ]
        
        results = []
        for test_case in test_cases:
            print(f"{Fore.YELLOW}执行{test_case['name']}...{Style.RESET_ALL}")
            try:
                response = requests.post(
                    f"{self.base_url}/chat",
                    json={"user_id": self.test_user_id, "query": test_case["query"]}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"{Fore.CYAN}问题: {test_case['query']}")
                    print(f"回答: {result['answer']}{Style.RESET_ALL}")
                    results.append({
                        "name": test_case["name"],
                        "query": test_case["query"],
                        "answer": result["answer"],
                        "success": True
                    })
                else:
                    print(f"{Fore.RED}请求失败，状态码: {response.status_code}")
                    print(f"错误信息: {response.text}{Style.RESET_ALL}")
                    results.append({
                        "name": test_case["name"],
                        "query": test_case["query"],
                        "error": response.text,
                        "success": False
                    })
            except Exception as e:
                print(f"{Fore.RED}执行查询时出错: {str(e)}{Style.RESET_ALL}")
                results.append({
                    "name": test_case["name"],
                    "query": test_case["query"],
                    "error": str(e),
                    "success": False
                })
            
            print("-" * 80)
        
        return results
    
    def test_all_modes(self):
        """测试所有模式"""
        # modes = ["base", "rag", "hybrid"]
        modes = ["hybrid"]
        mode_results = {}
        
        for mode in modes:
            print(f"\n{Fore.YELLOW}测试 {mode} 模式...{Style.RESET_ALL}")
            
            # 设置模式
            if not self.set_mode(mode):
                print(f"{Fore.RED}切换到 {mode} 模式失败，跳过测试{Style.RESET_ALL}")
                continue
            
            # 等待模式切换完成
            time.sleep(1)
            
            # 运行测试
            results = {
                "basic": self.test_basic_queries(),
                "product": self.test_product_queries(),
                "policy": self.test_policy_queries()
            }
            
            mode_results[mode] = results
            
            # 保存结果
            with open(f"{mode}_test_results.json", "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
        
        return mode_results
    
    def visualize_results(self, mode_results):
        """可视化测试结果"""
        if not mode_results:
            print(f"{Fore.RED}没有测试结果可供可视化{Style.RESET_ALL}")
            return
        
        # 计算成功率
        success_rates = {}
        for mode, results in mode_results.items():
            total_queries = 0
            successful_queries = 0
            for test_type, test_results in results.items():
                for result in test_results:
                    total_queries += 1
                    if result.get("success", False):
                        successful_queries += 1
            success_rates[mode] = (successful_queries / total_queries) * 100 if total_queries > 0 else 0
        
        # 创建柱状图
        plt.figure(figsize=(10, 6))
        plt.bar(success_rates.keys(), success_rates.values())
        plt.title("各模式查询成功率对比")
        plt.ylabel("成功率 (%)")
        plt.ylim(0, 100)
        
        # 在柱状图上标注具体数值
        for i, v in enumerate(success_rates.values()):
            plt.text(i, v + 1, f'{v:.1f}%', ha='center')
        
        # 保存图表
        plt.savefig("mode_comparison.png")
        print(f"{Fore.GREEN}测试结果可视化已保存为 mode_comparison.png{Style.RESET_ALL}")

def main():
    """主测试函数"""
    tester = CustomerServiceTester()
    
    # 检查服务器状态
    if not tester.check_server_status():
        return
    
    # 运行所有模式的测试
    mode_results = tester.test_all_modes()
    
    # 可视化结果
    tester.visualize_results(mode_results)
    
    # 恢复到默认的混合模式
    tester.set_mode("hybrid")
    
    print(f"\n{Fore.YELLOW}所有测试完成！{Style.RESET_ALL}")

if __name__ == "__main__":
    main() 