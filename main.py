import os
import time
import requests
from fastapi import FastAPI
from pydantic import BaseModel

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain import hub

# ============================================================
# КОНФИГУРАЦИЯ (всё через переменные окружения)
# ============================================================

TEAMOROUTER_API_KEY = os.environ["TEAMOROUTER_API_KEY"]
TEAMOROUTER_BASE_URL = os.environ.get("TEAMOROUTER_BASE_URL", "https://api.teamorouter.com/v1")

MESHY_API_KEY = os.environ.get("MESHY_API_KEY")
TRIPO_API_KEY = os.environ.get("TRIPO_API_KEY")
HUNYUAN_API_KEY = os.environ.get("HUNYUAN_API_KEY")
ONLINECOMPILER_API_KEY = os.environ.get("ONLINECOMPILER_API_KEY")

ORCHESTRATOR_MODEL = os.environ.get("ORCHESTRATOR_MODEL", "deepseek-flash-free")
CODER_MODEL = os.environ.get("CODER_MODEL", "claude-sonnet-5-5")

# ============================================================
# 1. ИНСТРУМЕНТЫ (TOOLS)
# ============================================================

@tool
def generate_3d_model(prompt: str, reference_image_url: str = "") -> str:
    """
    Генерирует 3D-модель (GLB) по текстовому описанию или референс-изображению.
    Автоматически перебирает бесплатные каналы: three.ws Forge -> Meshy -> Tripo3D -> Hunyuan3D.
    Возвращает URL готового GLB или сообщение об ошибке.
    """
    errors = []

    # --- Канал 1: three.ws Forge (бесплатно, без ключа) ---
    try:
        r = requests.post(
            "https://three.ws/api/forge",
            json={"prompt": prompt, "images": [reference_image_url] if reference_image_url else []},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        glb = data.get("glbUrl") or data.get("glb_url") or data.get("result_url")
        if glb:
            return f"[three.ws Forge] Готово: {glb}"
        job_id = data.get("job_id")
        if job_id:
            for _ in range(20):
                time.sleep(6)
                poll = requests.get(f"https://three.ws/api/forge?job={job_id}", timeout=30)
                if poll.status_code == 200:
                    pd = poll.json()
                    if pd.get("status") == "done":
                        return f"[three.ws Forge] Готово: {pd.get('glbUrl') or pd.get('result_url')}"
        errors.append("Forge: не вернул URL модели")
    except Exception as e:
        errors.append(f"Forge: {e}")

    # --- Канал 2: Meshy (бесплатный тариф) ---
    if MESHY_API_KEY:
        try:
            r = requests.post(
                "https://api.meshy.ai/openapi/v2/text-to-3d",
                headers={"Authorization": f"Bearer {MESHY_API_KEY}"},
                json={"prompt": prompt, "should_texture": True, "ai_model": "latest"},
                timeout=30,
            )
            r.raise_for_status()
            task_id = r.json()["result"]
            for _ in range(30):
                time.sleep(10)
                poll = requests.get(
                    f"https://api.meshy.ai/openapi/v2/text-to-3d/{task_id}",
                    headers={"Authorization": f"Bearer {MESHY_API_KEY}"},
                    timeout=30,
                )
                pd = poll.json()
                if pd.get("status") == "SUCCEEDED":
                    urls = pd.get("model_urls", {})
                    return f"[Meshy] Готово: {urls.get('glb') or urls.get('fbx') or list(urls.values())[0]}"
            errors.append("Meshy: таймаут")
        except Exception as e:
            errors.append(f"Meshy: {e}")

    # --- Канал 3: Tripo3D (бесплатный лимит) ---
    if TRIPO_API_KEY:
        try:
            r = requests.post(
                "https://openapi.tripo3d.ai/v3/generation/image-to-model",
                headers={"Authorization": f"Bearer {TRIPO_API_KEY}"},
                json={"input": reference_image_url or prompt, "model": "v3.1-20260211"},
                timeout=30,
            )
            r.raise_for_status()
            task_id = r.json().get("task_id")
            if task_id:
                for _ in range(30):
                    time.sleep(10)
                    poll = requests.get(
                        f"https://openapi.tripo3d.ai/v3/tasks/{task_id}",
                        headers={"Authorization": f"Bearer {TRIPO_API_KEY}"},
                        timeout=30,
                    )
                    pd = poll.json()
                    if pd.get("status") == "success":
                        return f"[Tripo3D] Готово: {pd.get('output', {}).get('model')}"
            errors.append("Tripo3D: не удалось")
        except Exception as e:
            errors.append(f"Tripo3D: {e}")

    # --- Канал 4: Hunyuan3D (бесплатные кредиты) ---
    if HUNYUAN_API_KEY:
        try:
            r = requests.post(
                "https://api.ai3d.cloud.tencent.com/v1/ai3d/submit",
                headers={"Authorization": f"Bearer {HUNYUAN_API_KEY}"},
                json={"Prompt": prompt},
                timeout=30,
            )
            r.raise_for_status()
            job_id = r.json().get("JobId")
            if job_id:
                for _ in range(30):
                    time.sleep(10)
                    poll = requests.post(
                        "https://api.ai3d.cloud.tencent.com/v1/ai3d/query",
                        headers={"Authorization": f"Bearer {HUNYUAN_API_KEY}"},
                        json={"JobId": job_id},
                        timeout=30,
                    )
                    pd = poll.json()
                    if pd.get("Status") == "SUCCEEDED":
                        return f"[Hunyuan3D] Готово: {pd.get('ResultUrl')}"
            errors.append("Hunyuan3D: не удалось")
        except Exception as e:
            errors.append(f"Hunyuan3D: {e}")

    return "Не удалось сгенерировать 3D ни через один канал.\n" + "\n".join(errors)


@tool
def test_csharp_code(code: str) -> str:
    """
    Отправляет C#-код в облачную песочницу OnlineCompiler.io.
    Возвращает stdout/stderr и статус выполнения.
    """
    if not ONLINECOMPILER_API_KEY:
        return "ONLINECOMPILER_API_KEY не задан. Установите переменную окружения."

    r = requests.post(
        "https://api.onlinecompiler.io/api/run-code-sync/",
        headers={"Authorization": ONLINECOMPILER_API_KEY, "Content-Type": "application/json"},
        json={"compiler": "dotnet-csharp-10", "code": code},
        timeout=60,
    )
    data = r.json()
    output = data.get("output", "")
    error = data.get("error", "")
    status = data.get("status", "")
    return f"Статус: {status}\nВывод: {output}\nОшибки: {error}"


@tool
def generate_csharp_for_unity(system_name: str, requirements: str) -> str:
    """
    Генерирует C#-скрипт для Unity через TeamoRouter (модель для кода).
    system_name: имя модуля (например, ClimateSim, ProceduralPlanet, StandSystem).
    requirements: конкретные требования к скрипту.
    """
    client = ChatOpenAI(
        model=CODER_MODEL,
        openai_api_key=TEAMOROUTER_API_KEY,
        openai_api_base=TEAMOROUTER_BASE_URL,
        temperature=0.2,
    )
    prompt = (
        f"Ты — опытный Unity-разработчик. Напиши C#-скрипт для игры «Хранитель Димы».\n"
        f"Модуль: {system_name}.\n"
        f"Требования: {requirements}\n"
        f"Код должен быть готов к использованию в Unity (HDRP), с using UnityEngine.\n"
        f"Верни только код без пояснений."
    )
    return client.invoke(prompt).content


# ============================================================
# 2. СБОРКА АГЕНТА
# ============================================================

tools = [generate_3d_model, test_csharp_code, generate_csharp_for_unity]
prompt_template = hub.pull("hwchase17/react")

orchestrator_llm = ChatOpenAI(
    model=ORCHESTRATOR_MODEL,
    openai_api_key=TEAMOROUTER_API_KEY,
    openai_api_base=TEAMOROUTER_BASE_URL,
    temperature=0,
)

agent = create_react_agent(orchestrator_llm, tools, prompt_template)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

# ============================================================
# 3. ВЕБ-СЕРВЕР
# ============================================================

app = FastAPI(title="AI Agent — God Simulator")

@app.get("/")
async def root():
    return {"status": "ok", "docs": "/docs"}
class AskRequest(BaseModel):
    query: str


@app.post("/ask")
async def ask(req: AskRequest):
    try:
        result = await agent_executor.ainvoke({"input": req.query})
        return {"response": result["output"]}
    except Exception as e:
        return {"error": str(e)}


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
