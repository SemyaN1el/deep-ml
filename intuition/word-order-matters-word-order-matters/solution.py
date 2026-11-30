import math

def position_tag(position, length):
    # position: where the word is (0 = the first word)
    # length: how many words the sentence has
    # return a list of numbers (at most 16) to add to that word
    a = []
    for i in range(8):
        x = position / 10000 ** (2 * i / 16)
        a.extend([math.sin(x), math.cos(x)])
    return a
