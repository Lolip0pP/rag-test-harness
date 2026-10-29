import os
import requests
import urllib3
from dotenv import load_dotenv

# Отключаем предупреждения о самоподписанном сертификате
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Загружаем переменные из .env файла
load_dotenv()

API_URL = os.getenv("API_URL", "").rstrip("/")
LLM = os.getenv("LLM")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
RERANK_MODEL = os.getenv("RERANK_MODEL")
BEARER = os.getenv("BEARER")
OPENWEBUI_API_KEY = os.getenv("OPENWEBUI_API_KEY")

BASE_URL = "http://localhost:3000"
HEALTH_URL = f"{BASE_URL}/health"
API_HEALTH_URL = f"{BASE_URL}/api/health"

# Путь к сертификату (если файл отсутствует, requests выдаст ошибку, тогда можно заменить на verify=False)
CERT_PATH = "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem"
VERIFY_SSL = CERT_PATH if os.path.exists(CERT_PATH) else False

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {BEARER}",
}


def check_llm():
    print(f"🤖 Проверка LLM ({LLM})...")
    url = f"{API_URL}/chat/completions"
    payload = {
        "model": LLM,
        "messages": [{"role": "user", "content": "Ответь одним словом: 'КАВАБАНГА!'"}],
    }

    try:
        response = requests.post(
            url=url, headers=headers, json=payload, verify=VERIFY_SSL
        )
        if response.status_code == 200:
            result = response.json()
            answer = result["choices"][0]["message"]["content"].strip()
            print(f"✅ Успешно! Ответ модели: {answer}\n")
        else:
            print(f"❌ Ошибка {response.status_code}: {response.text}\n")
    except Exception as e:
        print(f"💥 Ошибка запроса: {e}\n")


def check_embedding():
    print(f"🧠 Проверка Embedding ({EMBEDDING_MODEL})...")
    url = f"{API_URL}/embeddings"
    payload = {
        "model": EMBEDDING_MODEL,
        "input": "Тестовый текст для генерации эмбеддинга",
    }

    try:
        response = requests.post(
            url=url, headers=headers, json=payload, verify=VERIFY_SSL
        )
        if response.status_code == 200:
            result = response.json()
            # Проверяем структуру ответа OpenAI-compatible API
            vector_len = len(result["data"][0]["embedding"])
            print(f"✅ Успешно! Получен вектор размерностью: {vector_len}\n")
        else:
            print(f"❌ Ошибка {response.status_code}: {response.text}\n")
    except Exception as e:
        print(f"💥 Ошибка запроса: {e}\n")


def check_rerank():
    print(f"🎯 Проверка Rerank ({RERANK_MODEL})...")
    # Обратите внимание: эндпоинт /rerank или /v1/rerank зависит от настроек LiteLLM proxy
    url = f"{API_URL}/rerank"
    payload = {
        "model": RERANK_MODEL,
        "query": "Что такое LiteLLM?",
        "documents": [
            "LiteLLM — это прокси для работы с различными LLM.",
            "Сегодня на обед была пицца.",
            "Инструменты для реранжирования текста помогают улучшить поиск RAG.",
        ],
        "top_n": 2,
    }

    try:
        response = requests.post(
            url=url, headers=headers, json=payload, verify=VERIFY_SSL
        )
        if response.status_code == 200:
            result = response.json()
            # Обычно возвращается список результатов с индексами документов и скорами Relevance
            results = result.get("results", [])
            print(
                f"✅ Успешно! Топ-1 документ индекс: {results[0]['index']} (Score: {results[0]['relevance_score']:.4f})\n"
            )
        else:
            print(f"❌ Ошибка {response.status_code}: {response.text}\n")
    except Exception as e:
        print(f"💥 Ошибка запроса: {e}\n")


def check_openwebui(url, name):
    try:
        # Устанавливаем небольшой таймаут, чтобы скрипт не зависал, если сервер лежит
        response = requests.get(url, timeout=5, verify=False)

        # Получаем время ответа сервера в миллисекундах
        latency = int(response.elapsed.total_seconds() * 1000)

        if response.status_code == 200:
            print(f"✅ [{name}] Сервер доступен!")
            print(f"⏱️  Время ответа: {latency} ms")

            # Если эндпоинт вернул JSON (характерно для /api/health), выведем детали
            try:
                data = response.json()
                print(f"📊 Статус из JSON: {data}")
            except requests.exceptions.JSONDecodeError:
                # /health может возвращать просто текст или пустой OK
                pass
            return True
        else:
            print(
                f"⚠️ [{name}] Вернулся код {response.status_code}. Возможно, контейнер ещё запускается."
            )
            return False

    except requests.exceptions.ConnectionError:
        print(
            f"❌ [{name}] Ошибка подключения. Проверьте, активен ли SSH-туннель/порт-форвардинг."
        )
        return False
    except requests.exceptions.Timeout:
        print(f"⏳ [{name}] Превышено время ожидания ответа от сервера (Timeout).")
        return False


def test_openwebui_auth():
    headers = {
        "Authorization": f"Bearer {OPENWEBUI_API_KEY}",
        "Content-Type": "application/json",
    }
    # Проверяем доступный список моделей — это самый надежный эндпоинт
    url = f"{BASE_URL}/api/v1/models"

    try:
        response = requests.get(url, headers=headers, timeout=5)

        # Если статус не 200, сначала смотрим на текст ошибки
        if response.status_code != 200:
            print(f"❌ Ошибка сервера (Код {response.status_code})")
            print(f"📄 Ответ сервера: {response.text}")
            return False

        # Пытаемся распарсить JSON только при успешном коде
        try:
            data = response.json()
            print("✅ Авторизация успешна!")
            models = [m.get("id") for m in data.get("data", [])]
            print(f"🤖 Доступные в Open WebUI модели: {models}")
            return True
        except ValueError:
            print("❌ Сервер вернул код 200, но ответ не является JSON!")
            print(f"📄 Сырой ответ: {response.text}")
            return False

    except requests.exceptions.ConnectionError:
        print(
            "💥 Ошибка соединения: Не удалось подключиться к http://localhost:3000. Проверьте туннель."
        )
        return False


if __name__ == "__main__":
    if not BEARER:
        print("🔴 Критическая ошибка: Токен BEARER не найден в .env файле!")
        exit(1)

    check_llm()
    check_embedding()
    check_rerank()

    print(f"🔍 Проверяем Open WebUI на {BASE_URL}...\n")
    # Проверяем основной хелсчек
    success = check_openwebui(HEALTH_URL, "Основной Health")
    print("-" * 40)
    # Проверяем API хелсчек (он часто отдает расширенную инфу: uptime, pid)
    check_openwebui(API_HEALTH_URL, "API Health")
    test_openwebui_auth()
