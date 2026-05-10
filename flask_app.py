from flask import Flask, request, jsonify
import telepot
import urllib3
# from wordle import Wordle
from wordle_fast import Wordle


proxy_url = "http://proxy.server:3128"
telepot.api._pools = {
    'default': urllib3.ProxyManager(proxy_url=proxy_url, num_pools=3, maxsize=15, retries=False, timeout=30),
}
telepot.api._onetime_pool_spec = (urllib3.ProxyManager, dict(proxy_url=proxy_url, num_pools=3, maxsize=15, retries=False, timeout=30))

secret = "82d3e589-2199-4110-85e0-988f8a74f025"
bot = telepot.Bot('6515575011:AAHT6_FaOdoM50dXgxXpnDebVzAIbeUPf9U')
bot.deleteWebhook()

bot.setWebhook("https://yianhe.pythonanywhere.com/{}".format(secret), max_connections=15)

app = Flask(__name__)

user = {}
SOLVER_MODE = "SOLVER"
WORDLE_MODE = "WORDLE"


class Chat():
    def __init__(self, chatId) -> None:
        self.id = chatId


class Message():
    def __init__(self, chatId, text ) -> None:
        self.chat = Chat(chatId)
        self.text = text

def userChecker( message ):

    return "user_{0}".format ( message.chat.id ) in user.keys()

def genStatus( message ):

    WordleSession = user[ "user_{0}".format ( message.chat.id ) ]

    reply = ""
    for oneOfGuess, oneOfScore in zip( WordleSession.guess, WordleSession.scores ):
        reply = reply + " guess: " +  oneOfGuess.upper() + "\n" + "score: " + oneOfScore + "\n"

    return reply

def hello( message ):
    bot.sendMessage( message.chat.id, "hi there" )


def newSession( message ):

    if userChecker( message ):

        WordleSession = user[ "user_{0}".format ( message.chat.id )]
        WordleSession.reset()
        # WordleSession._mode = "WORDLE"

    else:
        user[ "user_{0}".format ( message.chat.id )] = Wordle()

    # print( user[ "user_{0}".format ( message.chat.id )].answer )
    bot.sendMessage( message.chat.id, "Enter a 5 letter word for guess: " )

def start( message ):

    user[ "user_{0}".format ( message.chat.id )] = Wordle()

    bot.sendMessage( message.chat.id, "Enter /wordle to start a game \n Enter /hint to get a hint \n use /solver to solve " )

def getHint( message ):

    if not userChecker( message ):
        bot.sendMessage( message.chat.id, "/wordle to start" )
        return

    WordleSession = user[ "user_{0}".format ( message.chat.id )]

    currentHint = WordleSession.genHintOptimal()

    bot.sendMessage( message.chat.id, "try: *{0}*".format( currentHint.upper()), parse_mode="Markdown" )

def rollback( message ):

    if not userChecker( message ):
        return


    WordleSession = user[ "user_{0}".format ( message.chat.id )]

    if WordleSession.mode != SOLVER_MODE:
        return

    WordleSession.guess = WordleSession.guess[:-1]
    WordleSession.scores = WordleSession.scores[:-1]

    WordleSession.choiceSpace = WordleSession.allWords

    for guess, score in zip( WordleSession.guess, WordleSession.scores ):
        WordleSession.updateChoices( guess, score )


    reply = genStatus( message )
    # print( user[ "user_{0}".format ( message.chat.id )].answer )
    bot.sendMessage( message.chat.id, "Here are your guesses and scores: \n" +reply )
    bot.sendMessage( message.chat.id, "Please eneter a new guess: "  )

def solverStart( message ):

    if not userChecker( message ):
        user[ "user_{0}".format ( message.chat.id )] = Wordle()
        user[ "user_{0}".format ( message.chat.id )].mode = SOLVER_MODE
    else:

        WordleSession = user[ "user_{0}".format ( message.chat.id )]
        WordleSession.reset( SOLVER_MODE )
    bot.sendMessage( message.chat.id, "Ener the first 5 letter word guess you made: " )



def reply_to_message_command(  message ):


    if message.text =="/hello":
        hello(message)
    elif message.text == "/wordle":
        newSession( message)
    elif message.text == "/start":
        start(message)
    elif message.text =="/hint":
        getHint( message )
    elif message.text=="/rollback":
        rollback(message)
    elif message.text =="/solver":
        solverStart( message )


def isFiveLetter( message ):

    if not userChecker( message ):
        return False

    WordleSession = user[ "user_{0}".format ( message.chat.id )]

    letter = message.text.lower()

    return letter in WordleSession.allWords.values


def getGuess(message):

    WordleSession = user[ "user_{0}".format ( message.chat.id )]
    guess = message.text.lower()
    WordleSession.getGuess( guess )


    mode = WordleSession.mode
    ## if Solver we need score

    if mode == SOLVER_MODE :

        if len( WordleSession.choiceSpace ) ==1:

            bot.sendMessage( message.chat.id, "Use /rollback if *{0}* was not ur answer, or /solver or /wordle for a new session".format( WordleSession.hint.upper() ), parse_mode="Markdown"  )
            return

        bot.sendMessage( message.chat.id, "Please provide the score from Wordle for *{0}*: ".format( guess.upper()), parse_mode= "Markdown" )

    else:

        # print( WordleSession.guess[-1], WordleSession.answer)
        newScore = WordleSession.getScore( WordleSession.guess[-1] )

        if newScore =="22222":
            reply = "you Win. Session Ended"

            WordleSession.reset()
        else:
            WordleSession.updateChoices( WordleSession.guess[-1], WordleSession.scores[-1] )

            reply = genStatus( message )

        bot.sendMessage( message.chat.id, reply )


def notFiveLetter( message ):

    if not userChecker( message ):
        return False

    WordleSession = user[ "user_{0}".format ( message.chat.id )]

    if len( WordleSession.guess ) > len( WordleSession.scores ):
        return False

    if ( WordleSession.mode == SOLVER_MODE ) and ( len( WordleSession.choiceSpace ) ==1 ):
        return False

    if "/" in message.text:
        return False


    return not isFiveLetter( message )

def askUserForFiveLetter(message):

    bot.sendMessage( message.chat.id, "please enter a proper five letter word" )


def isValidScore( message ):

    if not userChecker( message ):
        return False

    if "/" in message.text:
        return False


    WordleSession = user[ "user_{0}".format ( message.chat.id )]

    if len( WordleSession.choiceSpace ) == 1:
        return False


    if WordleSession.guess == []:
        return False

    if WordleSession.mode != SOLVER_MODE:
        return False

    score = message.text

    if score.isdigit():
        return len( score ) == 5
    else:
        return False

def updateScore(message):

    score = message.text

    WordleSession = user[ "user_{0}".format ( message.chat.id )]


    if len( WordleSession.choiceSpace ) ==1:

        bot.sendMessage( message.chat.id, "Use /rollback if *{0}* was not ur answer, or /solver or /wordle for a new session".format( WordleSession.hint.upper() ) , parse_mode="Markdown" )
        return


    WordleSession.scores.append( score )

    if len( WordleSession.scores ) == len( WordleSession.guess )+1:
        WordleSession.getGuess( WordleSession.hint )

    assert len( WordleSession.scores ) == len( WordleSession.guess )

    nextChoices = WordleSession.seeNextChoices( WordleSession.guess[-1], score  )

    if len( nextChoices ) == 0:
        bot.sendMessage( message.chat.id, "Very likely you made a typo for score or guess, please check" )
        bot.sendMessage( message.chat.id, "Use /rollback to rollback a guess, below are your current guesses and scores" )
        bot.sendMessage( message.chat.id, ""+ genStatus( message ) )
        bot.sendMessage( message.chat.id, "Or the answer is missing from our dictionary... :( " )

        return


    WordleSession.updateChoices( WordleSession.guess[-1], score )

    hint = WordleSession.genHintOptimal().upper()

    if len( WordleSession.choiceSpace ) == 1:
        bot.sendMessage( message.chat.id, "Answer is: *{0}*".format( hint), parse_mode="Markdown" )
        bot.sendMessage( message.chat.id, "Use /rollback to rollback a guess, if you think you made a typo" )
        bot.sendMessage( message.chat.id, ""+ genStatus( message ) )
        return

    bot.sendMessage( message.chat.id, "try: *{0}*".format( hint.upper() ) , parse_mode="Markdown" )
    bot.sendMessage( message.chat.id, "Please provide the score for *{0}* or enter the word you actually tried: ".format( hint.upper() ) , parse_mode="Markdown")


def isNOTValidScore( message ):

    if not userChecker( message ):
        return False

    if "/" in message.text:
        return False

    WordleSession = user[ "user_{0}".format ( message.chat.id )]

        # WordleSession = user[ "user_{0}".format ( message.chat.id )]

    if len( WordleSession.choiceSpace ) ==1 :

        return False

    if WordleSession.guess == []:
        return False
    if WordleSession.mode != SOLVER_MODE:
        return False

    return not( isValidScore(message) )

def notGoodScore(message):
    bot.sendMessage( message.chat.id, "Enter a five digit score")

def reply_to_message( message ):

    if not userChecker( message ):
        return

    if isFiveLetter(message):
        getGuess( message )
    elif isValidScore( message):
        updateScore( message )

    elif notFiveLetter(message):
        askUserForFiveLetter( message )
    elif isNOTValidScore( message):
        notGoodScore( message )




@app.route('/')
def index():
#    print('Request for index page received')
   return "<h> hi, this is my Telegram Wordle solver bot and API for the Chrome Extension !<h>"

@app.route("/get-hint/<guessAndScore>")
def genhint( guessAndScore ):

    gSDict = { i[:5]: i[5:] for i in guessAndScore.split("-") }

    wordleSession = Wordle()

    for guess, score in gSDict.items():
        wordleSession.getGuess( guess )
        wordleSession.getScore( score )

        wordleSession.updateChoices( guess, score )

    if len ( wordleSession.choiceSpace ) > 0:
        hint = wordleSession.genHintOptimal()
    else:
        nextHint = {
        "hint" : "sth is wrong; either typo or the word doesn exist",
        }
        return jsonify( nextHint ), 300


    nextHint = {
        "hint" : hint,
        "possible_choices" : len( wordleSession.choiceSpace ),
        "guess_and_score": gSDict
    }


    return jsonify( nextHint ), 200

@app.route("/get-hint-multi/<guessAndScore>")
def genNhint( guessAndScore ):

    gSDict = { i[:5]: i[5:] for i in guessAndScore.split("-") }

    wordleSession = Wordle()

    guess_progress = []

    for guess, score in gSDict.items():
        wordleSession.getGuess( guess )
        wordleSession.getScore( score )

        wordleSession.updateChoices( guess, score )

        guess_progress.append( len( wordleSession.choiceSpace ) )
    if len ( wordleSession.choiceSpace ) > 0:
        hint = wordleSession.genNHintOptimal( n=5 )
    else:
        nextHint = {
        "hint" : "sth is wrong; either typo or the word doesn exist",
        }
        return jsonify( nextHint ), 300


    nextHint = {
        "hint" : hint[0],
        "possible_choices" : len( wordleSession.choiceSpace ),
        "guess_and_score": gSDict,
        'top_hints': hint,
        'progress_tracker': guess_progress
    }


    return jsonify( nextHint ), 200

@app.route('/{}'.format(secret), methods=["POST"])
def telegram_webhook():
    update = request.get_json()
    if "message" in update:
        chat_id = update["message"]["chat"]["id"]
        if "text" in update["message"]:

            text = update["message"]["text"]

            message = Message(chat_id, text)

            if text[0] == "/":
                reply_to_message_command( message )
            else:
                reply_to_message( message )


            # bot.sendMessage(chat_id, "From the web: you said '{}'".format(text))
        else:
            bot.sendMessage(chat_id, "From the web: sorry, I didn't understand that kind of message")
    return "OK"
