TITLE_CHAR = "*"
SECTION_CHAR = "+"
SEPARATOR_CHAR = "="


def nl():
    print("")
    return

def title(words):
    separator_length = len(words) + 8
    t = 3 * TITLE_CHAR + " " + words + " " + TITLE_CHAR * 3
    separator = separator_length * SEPARATOR_CHAR
    print(separator)
    print(t.upper())
    print(separator)
    nl()
    return t

def section(words):
    separator_length = len(words) + 10
    s = 3 * SECTION_CHAR + " " + words + " " + SECTION_CHAR * 3
    separator = separator_length * SEPARATOR_CHAR
    print(s)
    print(separator)
    return s
