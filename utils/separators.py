MAX_WIDTH = 100
TITLE_CHAR = "*"
SECTION_CHAR = "-"
SEPARATOR_CHAR = "_"


def title(words):
    half = (MAX_WIDTH - len(words)) // 2
    title = TITLE_CHAR * half + " " + words + " " + TITLE_CHAR * half
    print(title)
    return title

def section(words):
    half = (MAX_WIDTH - len(words) - 15) // 2
    title = SECTION_CHAR * half + " " + words + " " + TITLE_CHAR * half
    print(title)
    return title

def separator():
    sep = SEPARATOR_CHAR * MAX_WIDTH
    print(sep)
    return sep

def nl():
    print("\n")
    return
