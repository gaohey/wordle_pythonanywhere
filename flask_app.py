"""
flask_app.py — Wordle Solver Telegram Bot & API

Uses wordle_solver (likelihood-weighted ranking) with a precomputed pattern matrix.
The matrix is loaded ONCE at server startup and shared across all users.
All hint requests are near-instant (< 200ms).

USAGE:
  Run directly:  python flask_app.py
  Deploy to PythonAnywhere: configure as WSGI app pointing to app
"""

from __future__ import annotations

import re
import sys
import traceback

from flask import Flask, request, jsonify
import telepot
import urllib3

from wordle_solver import (
    WordleV3,
    init_global_matrix,
    create_session,
)

# ---------------------------------------------------------------------------
# Telegram bot configuration
# ---------------------------------------------------------------------------

proxy_url = "http://proxy.server:3128"
telepot.api._pools = {
    'default': urllib3.ProxyManager(
        proxy_url=proxy_url, num_pools=3, maxsize=15, retries=False, timeout=30
    ),
}
telepot.api._onetime_pool_spec = (
    urllib3.ProxyManager,
    dict(proxy_url=proxy_url, num_pools=3, maxsize=15, retries=False, timeout=30),
)

secret = "82d3e589-2199-4110-85e0-988f8a74f025"
bot = telepot.Bot('6515575011:AAHT6_FaOdoM50dXgxXpnDebVzAIbeUPf9U')
try:
    bot.deleteWebhook()
    bot.setWebhook(
        "https://yianhe.pythonanywhere.com/{}".format(secret), max_connections=15
    )
except Exception:
    print("WARNING: Telegram webhook setup failed (proxy down?):", file=sys.stderr)
    traceback.print_exc(file=sys.stderr)

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Initialize the global pattern matrix ONCE at import time.
# Loads precomputed matrix from disk. On first run, builds the matrix (~60-90s one-time).
# Subsequent runs: loads from cached .npz chunks (~1-2s).
# ---------------------------------------------------------------------------
print("Initializing global pattern matrix...")
init_global_matrix()
print("Pattern matrix ready.")

# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------

user: dict[str, WordleV3] = {}
SOLVER_MODE = "SOLVER"
WORDLE_MODE = "WORDLE"


class Chat:
    def __init__(self, chatId: int) -> None:
        self.id = chatId


class Message:
    def __init__(self, chatId: int, text: str) -> None:
        self.chat = Chat(chatId)
        self.text = text


def user_key(message: Message) -> str:
    return "user_{}".format(message.chat.id)


def userChecker(message: Message) -> bool:
    return user_key(message) in user


def genStatus(message: Message) -> str:
    session = user[user_key(message)]
    lines = []
    for oneOfGuess, oneOfScore in zip(session.guess, session.scores):
        lines.append(" guess: {}  score: {}".format(oneOfGuess.upper(), oneOfScore))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def hello(message: Message) -> None:
    bot.sendMessage(message.chat.id, "hi there")


def newSession(message: Message) -> None:
    key = user_key(message)
    if key in user:
        user[key].reset()
    else:
        user[key] = create_session()
    bot.sendMessage(message.chat.id, "Enter a 5 letter word for guess: ")


def start(message: Message) -> None:
    user[user_key(message)] = create_session()
    bot.sendMessage(
        message.chat.id,
        "Enter /wordle to start a game \n"
        "Enter /hint to get a hint \n"
        "use /solver to solve ",
    )


def getHint(message: Message) -> None:
    if not userChecker(message):
        bot.sendMessage(message.chat.id, "/wordle to start")
        return

    session = user[user_key(message)]
    currentHint = session.genHintOptimal()
    bot.sendMessage(
        message.chat.id,
        "try: *{}*".format(currentHint.upper()),
        parse_mode="Markdown",
    )


def rollback(message: Message) -> None:
    if not userChecker(message):
        return

    session = user[user_key(message)]
    if session.mode != SOLVER_MODE:
        return

    session.guess = session.guess[:-1]
    session.scores = session.scores[:-1]
    session.choiceSpace = session.allWords

    for guess, score in zip(session.guess, session.scores):
        session.updateChoices(guess, score)

    reply = genStatus(message)
    bot.sendMessage(
        message.chat.id, "Here are your guesses and scores: \n" + reply
    )
    bot.sendMessage(message.chat.id, "Please enter a new guess: ")


def solverStart(message: Message) -> None:
    key = user_key(message)
    if key not in user:
        user[key] = create_session()
        user[key].mode = SOLVER_MODE
    else:
        user[key].reset(SOLVER_MODE)
    bot.sendMessage(
        message.chat.id, "Enter the first 5 letter word guess you made: "
    )


# ---------------------------------------------------------------------------
# Message routing
# ---------------------------------------------------------------------------


def reply_to_message_command(message: Message) -> None:
    text = message.text
    if text == "/hello":
        hello(message)
    elif text == "/wordle":
        newSession(message)
    elif text == "/start":
        start(message)
    elif text == "/hint":
        getHint(message)
    elif text == "/rollback":
        rollback(message)
    elif text == "/solver":
        solverStart(message)


def isFiveLetter(message: Message) -> bool:
    if not userChecker(message):
        return False
    session = user[user_key(message)]
    return message.text.lower() in session.allWords.values


def getGuess(message: Message) -> None:
    session = user[user_key(message)]
    guess = message.text.lower()
    session.getGuess(guess)

    if session.mode == SOLVER_MODE:
        if len(session.choiceSpace) == 1:
            bot.sendMessage(
                message.chat.id,
                "Use /rollback if *{}* was not ur answer, "
                "or /solver or /wordle for a new session".format(
                    session.hint.upper()
                ),
                parse_mode="Markdown",
            )
            return

        bot.sendMessage(
            message.chat.id,
            "Please provide the score from Wordle for *{}*: ".format(
                guess.upper()
            ),
            parse_mode="Markdown",
        )
    else:
        newScore = session.getScore(session.guess[-1])
        if newScore == "22222":
            reply = "you Win. Session Ended"
            session.reset()
        else:
            session.updateChoices(session.guess[-1], session.scores[-1])
            reply = genStatus(message)

        bot.sendMessage(message.chat.id, reply)


def notFiveLetter(message: Message) -> bool:
    if not userChecker(message):
        return False
    session = user[user_key(message)]

    if len(session.guess) > len(session.scores):
        return False
    if session.mode == SOLVER_MODE and len(session.choiceSpace) == 1:
        return False
    if "/" in message.text:
        return False
    return not isFiveLetter(message)


def askUserForFiveLetter(message: Message) -> None:
    bot.sendMessage(message.chat.id, "please enter a proper five letter word")


def isValidScore(message: Message) -> bool:
    if not userChecker(message):
        return False
    if "/" in message.text:
        return False

    session = user[user_key(message)]
    if len(session.choiceSpace) == 1:
        return False
    if not session.guess:
        return False
    if session.mode != SOLVER_MODE:
        return False

    score = message.text
    return score.isdigit() and len(score) == 5


def updateScore(message: Message) -> None:
    score = message.text
    session = user[user_key(message)]

    if len(session.choiceSpace) == 1:
        bot.sendMessage(
            message.chat.id,
            "Use /rollback if *{}* was not ur answer, "
            "or /solver or /wordle for a new session".format(
                session.hint.upper()
            ),
            parse_mode="Markdown",
        )
        return

    session.scores.append(score)

    if len(session.scores) == len(session.guess) + 1:
        session.getGuess(session.hint)

    assert len(session.scores) == len(session.guess)

    nextChoices = session.seeNextChoices(session.guess[-1], score)

    if len(nextChoices) == 0:
        bot.sendMessage(
            message.chat.id,
            "Very likely you made a typo for score or guess, please check",
        )
        bot.sendMessage(
            message.chat.id,
            "Use /rollback to rollback a guess, below are your current guesses and scores",
        )
        bot.sendMessage(message.chat.id, "" + genStatus(message))
        bot.sendMessage(
            message.chat.id,
            "Or the answer is missing from our dictionary... :( ",
        )
        return

    session.updateChoices(session.guess[-1], score)
    hint = session.genHintOptimal().upper()

    if len(session.choiceSpace) == 1:
        bot.sendMessage(
            message.chat.id,
            "Answer is: *{}*".format(hint),
            parse_mode="Markdown",
        )
        bot.sendMessage(
            message.chat.id,
            "Use /rollback to rollback a guess, if you think you made a typo",
        )
        bot.sendMessage(message.chat.id, "" + genStatus(message))
        return

    bot.sendMessage(
        message.chat.id,
        "try: *{}*".format(hint.upper()),
        parse_mode="Markdown",
    )
    bot.sendMessage(
        message.chat.id,
        "Please provide the score for *{}* or enter the word you actually tried: ".format(
            hint.upper()
        ),
        parse_mode="Markdown",
    )


def isNOTValidScore(message: Message) -> bool:
    if not userChecker(message):
        return False
    if "/" in message.text:
        return False

    session = user[user_key(message)]
    if len(session.choiceSpace) == 1:
        return False
    if not session.guess:
        return False
    if session.mode != SOLVER_MODE:
        return False
    return not isValidScore(message)


def notGoodScore(message: Message) -> None:
    bot.sendMessage(message.chat.id, "Enter a five digit score")


def reply_to_message(message: Message) -> None:
    if not userChecker(message):
        return

    if isFiveLetter(message):
        getGuess(message)
    elif isValidScore(message):
        updateScore(message)
    elif notFiveLetter(message):
        askUserForFiveLetter(message)
    elif isNOTValidScore(message):
        notGoodScore(message)


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------


@app.route('/')
def index():
    return "<h1>hi, this is my Telegram Wordle solver bot and API for the Chrome Extension!</h1>"


def replay(guessAndScore: str) -> tuple[WordleV3, list[tuple[str, str]], list[int]]:
    """Rebuild a game from "raise00001-toled02021"; ValueError if malformed."""
    turns = [(i[:5].lower(), i[5:]) for i in guessAndScore.split("-")]
    for guess, score in turns:
        if not re.fullmatch("[a-z]{5}", guess) or not re.fullmatch("[012]{5}", score):
            raise ValueError("expected five letters then five digits (0-2) per guess")

    session = create_session()
    # ?hard=1 limits hints to words that could be the answer
    session.hard_mode = request.args.get("hard") == "1"
    progress = []
    for guess, score in turns:
        session.getGuess(guess)
        # The score comes from the player. session.getScore() would re-score it
        # against this session's random answer and always record "00000".
        session.scores.append(score)
        session.updateChoices(guess, score)
        progress.append(len(session.choiceSpace))
    return session, turns, progress


def no_match():
    return jsonify({
        "hint": "sth is wrong; either typo or the word doesn exist",
    }), 300


@app.route("/get-hint/<guessAndScore>")
def genhint(guessAndScore: str):
    try:
        session, turns, progress = replay(guessAndScore)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    if not progress[-1]:
        return no_match()

    return jsonify({
        "hint": session.genHintOptimal(),
        "possible_choices": progress[-1],
        "guess_and_score": dict(turns),
    }), 200


@app.route("/get-hint-multi/<guessAndScore>")
def genNhint(guessAndScore: str):
    try:
        session, turns, progress = replay(guessAndScore)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    if not progress[-1]:
        return no_match()

    hint = session.genNHintOptimal(n=5)
    return jsonify({
        "hint": hint[0],
        "possible_choices": progress[-1],
        "guess_and_score": dict(turns),
        "top_hints": hint,
        "progress_tracker": progress,
    }), 200


@app.route('/{}'.format(secret), methods=["POST"])
def telegram_webhook():
    update = request.get_json()
    if "message" in update:
        chat_id = update["message"]["chat"]["id"]
        if "text" in update["message"]:
            text = update["message"]["text"]
            message = Message(chat_id, text)

            if text[0] == "/":
                reply_to_message_command(message)
            else:
                reply_to_message(message)
        else:
            bot.sendMessage(
                chat_id,
                "From the web: sorry, I didn't understand that kind of message",
            )
    return "OK"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
