# The answer prompt follows lmms_eval/tasks/vstat (utils.py and vstat.yaml).
MCQ_POST_PROMPT = "Do not response anything other than a single letter from the given choices!"
NA_POST_PROMPT = "Do not response anything other than a single number!"
_COUNT = "Return only the final count as a single integer.\nAnswer:"
NUMERICAL_INSTRUCTIONS = {
    "book": "Return only a single integer (positive, negative, or 0).\nAnswer:",
    **{f"packing_order_{c}": _COUNT for c in ["green", "blue", "yellow", "chopsticks"]},
    **{f"showing_card_count_{c}": _COUNT for c in ["diamond", "heart", "club", "spade"]},
}


def _mcq_instruction(n_choices):
    letters = "ABCD"[:n_choices]
    if len(letters) < 2:
        return ""
    return f"Please answer with the letter ({', '.join(letters[:-1])}, or {letters[-1]})."


def direct_answer(item, note=None):
    body = "Watch the full video carefully before answering."
    if note:
        body += f"\n\n{note}"
    body += f"\n\nQuestion: {item['question']}"
    if item["is_mcq"]:
        instruction, post = _mcq_instruction(len(item["choices"])), MCQ_POST_PROMPT
    else:
        instruction, post = NUMERICAL_INSTRUCTIONS.get(item["source_task"]), NA_POST_PROMPT
    if instruction:
        body += f"\n\n{instruction}"
    return f"{body}\n\n{post}"


def _stem(item):
    return item["question"].split("\n")[0]


# Asked with the two options in both orders (routing.py).
def is_strike_count(item, yes_first=True):
    yes = "Yes: it asks how many times such a strike happens."
    no = "No: it asks about something else."
    a, b = (yes, no) if yes_first else (no, yes)
    return ("Read this question about a video and decide what kind of question it is. Do not answer it.\n\n"
            f"Question: {_stem(item)}\n\n"
            "The kind we are looking for: the answer is how many times something is struck, where each time is one "
            "quick, large movement that makes contact, such as a racket, hand, fist or foot hitting a ball, or a "
            "punch at an opponent. Each strike is over within a second and is easy to see.\n"
            "Not this kind: counting results or successes (goals, points, shots that go in, successful passes), "
            "counting slow or small movements (turning or tightening something, a climber's hand or foot on a hold), "
            "counting different or distinct people or things, a percentage or ratio, or anything that is not a number "
            "of strikes.\n\n"
            f"Is the question of this kind?\nA. {a}\nB. {b}\n\nAnswer with A or B.")


def where_to_look(item, duration):
    return (f"These are evenly spaced frames from a {duration:.1f}s video, with timestamps.\n\nQuestion: "
            f"{item['question']}\n\nTo answer it, which part of the video do you most need to see in more detail?\n"
            "A. The beginning (the first quarter)\nB. The second quarter\nC. The third quarter\n"
            "D. The end (the last quarter)\nE. All of it equally\n\nAnswer with A, B, C, D or E.")


def count_part(item, i, k, t0, t1):
    return (f"These frames are part {i + 1} of {k} of the video, from {t0:.1f}s to {t1:.1f}s. Answer the question "
            f"below for this part only: count only what happens within these frames, and answer 0 if it does not "
            f"happen here.\n\nQuestion: {_stem(item)}\n\n"
            f"Return only the count for this part as a single integer.")


# Tracking (tracking.py).
def what_to_track(item):
    return (f"Here is a video and a question about it.\n\nQuestion: {_stem(item)}\n\n"
            "Do not answer the question. Before anyone answers it, an object tracker will follow every object of one "
            "kind through the video. Which kind of object in the video should the tracker follow to help with this "
            "question? Reply with only the name of that kind of object: a noun of one or two words, in the singular.")


def _numbers(noun):
    return (f"An object tracker found every {noun} in the video and drew a number next to each one; an object keeps its "
            "number for the whole video.")


def pick_object(item, noun):
    return (f"Here is a video and a question about it. {_numbers(noun)}\n\nQuestion: {_stem(item)}\n\n"
            "Do not answer the question. Which one of the numbered objects is the most worth following to answer it? "
            "Reply with its number only.")


def answer_with_numbers(item, noun, red):
    note = _numbers(noun)
    if red:
        note += " The number of the one most worth following for this question is in red."
    return direct_answer(item, note)
