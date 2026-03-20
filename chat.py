import requests
import json

def chat_with_bot():
    url = "http://localhost:5000/chat"
    headers = {"Content-Type": "application/json"}
    user_id = "user1"

    print("欢迎使用客服系统！(输入 'quit' 退出)")
    
    while True:
        query = input("\n请输入您的问题: ")
        if query.lower() == 'quit':
            break
            
        try:
            data = {
                "user_id": user_id,
                "query": query
            }
            response = requests.post(url, headers=headers, json=data)
            result = response.json()
            
            if result["status"] == "success":
                print("\n客服回答:", result["answer"])
            else:
                print("\n错误:", result["message"])
                
        except requests.exceptions.ConnectionError:
            print("\n错误: 无法连接到服务器，请确保服务器已启动(python logic.py)")
        except Exception as e:
            print("\n发生错误:", str(e))

if __name__ == "__main__":
    chat_with_bot()