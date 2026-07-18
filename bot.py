import logging
import os
from collections import defaultdict

from dotenv import load_dotenv
from openai import OpenAI
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

if not TELEGRAM_BOT_TOKEN or not GROQ_API_KEY:
    raise RuntimeError("Set TELEGRAM_BOT_TOKEN and GROQ_API_KEY in .env")

# Groq предоставляет OpenAI-совместимый API, поэтому используем клиент openai
# с указанием base_url на Groq.
groq_client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

SYSTEM_PROMPT = "Ты дружелюбный ассистент, который отвечает кратко и по делу."

# У Groq нет объекта "chat session" как у Gemini, поэтому историю диалога
# храним вручную — список сообщений в формате OpenAI Chat Completions.
chat_histories: dict[int, list[dict]] = defaultdict(list)


def get_history(user_id: int) -> list[dict]:
    if not chat_histories[user_id]:
        chat_histories[user_id] = [{"role": "system", "content": SYSTEM_PROMPT}]
    return chat_histories[user_id]


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Привет! Я бот с ИИ на базе Groq.\n\n"
        "Просто напиши сообщение — я отвечу.\n"
        "/clear — начать диалог заново"
    )


async def clear_history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    chat_histories[user_id] = [{"role": "system", "content": SYSTEM_PROMPT}]
    await update.message.reply_text("История диалога очищена.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = update.message.text
    user_id = update.effective_user.id

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    history = get_history(user_id)
    history.append({"role": "user", "content": user_text})

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=history,
        )
        reply = response.choices[0].message.content or "Не удалось получить ответ от модели."
        history.append({"role": "assistant", "content": reply})
    except Exception:
        logger.exception("Groq request failed for user %s", user_id)
        reply = "Произошла ошибка при обращении к Groq. Попробуй позже."
        # откатываем последнее сообщение пользователя, чтобы не засорять историю
        history.pop()

    await update.message.reply_text(reply)


def main() -> None:
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("clear", clear_history))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot started")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
