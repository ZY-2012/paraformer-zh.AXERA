"""Port of FunASR postprocess_utils.sentence_postprocess (no timestamps)."""
from __future__ import annotations


def isChinese(ch: str) -> bool:
    return ("\u4e00" <= ch <= "\u9fff") or ("\u0030" <= ch <= "\u0039") or ch == "@"


def _clean(i):
    s = i.decode("utf-8") if isinstance(i, (bytes, bytearray)) else str(i)
    for x in (" ", "</s>", "<s>", "<unk>", "<OOV>"):
        s = s.replace(x, "")
    return s


def isAllChinese(word) -> bool:
    wl = [_clean(i) for i in word]
    return bool(wl) and all(isChinese(ch) for ch in wl)


def isAllAlpha(word) -> bool:
    wl = [_clean(i) for i in word]
    if not wl:
        return False
    for ch in wl:
        if not ch.isalpha() and ch != "'":
            return False
        if ch.isalpha() and isChinese(ch):
            return False
    return True


def abbr_dispose(words):
    n = len(words)
    out = []
    abbr_begin, abbr_end = [], []
    last_num = -1
    for num in range(n):
        if num <= last_num:
            continue
        if len(words[num]) == 1 and words[num].encode("utf-8").isalpha():
            if (num + 1 < n and words[num + 1] == " " and num + 2 < n
                    and len(words[num + 2]) == 1
                    and words[num + 2].encode("utf-8").isalpha()):
                abbr_begin.append(num)
                num += 2
                abbr_end.append(num)
                while True:
                    num += 1
                    if num < n and words[num] == " ":
                        num += 1
                        if (num < n and len(words[num]) == 1
                                and words[num].encode("utf-8").isalpha()):
                            abbr_end.pop()
                            abbr_end.append(num)
                            last_num = num
                        else:
                            break
                    else:
                        break
    last_num = -1
    for num in range(n):
        if num <= last_num:
            continue
        if num in abbr_begin:
            abbr_word = words[num].upper()
            num += 1
            while num < n:
                if num in abbr_end:
                    abbr_word += words[num].upper()
                    last_num = num
                    break
                elif words[num].encode("utf-8").isalpha():
                    abbr_word += words[num].upper()
                num += 1
            out.append(abbr_word)
        else:
            out.append(words[num])
    return out


def sentence_postprocess(words):
    middle, word_lists = [], []
    word_item = ""
    for i in words:
        word = i.decode("utf-8") if isinstance(i, (bytes, bytearray)) else str(i)
        if word in ("<s>", "</s>", "<unk>", "<OOV>"):
            continue
        middle.append(word)

    if isAllChinese(middle):
        for ch in middle:
            word_lists.append(ch.replace(" ", ""))
    elif isAllAlpha(middle):
        for ch in middle:
            if "@@" in ch:
                word_item += ch.replace("@@", "")
            else:
                word_item += ch
                word_lists.append(word_item)
                word_lists.append(" ")
                word_item = ""
    else:
        alpha_blank = False
        for ch in middle:
            if word_item and "@@" not in ch and not isAllAlpha(ch):
                word_lists.append(word_item)
                word_item = ""
            if isAllChinese(ch):
                if alpha_blank:
                    word_lists.pop()
                word_lists.append(ch)
                alpha_blank = False
            elif "@@" in ch:
                word_item += ch.replace("@@", "")
                alpha_blank = False
            elif isAllAlpha(ch):
                word_item += ch
                word_lists.append(word_item)
                word_lists.append(" ")
                word_item = ""
                alpha_blank = True
            else:
                if alpha_blank:
                    word_lists.pop()
                word_lists.append(ch)
                alpha_blank = False
    if word_item:
        word_lists.append(word_item)
    word_lists = abbr_dispose(word_lists)
    real = [ch for ch in word_lists if ch != " "]
    return "".join(word_lists).strip(), real


def ids_to_text(ids, tokens):
    words = []
    for i in ids:
        if i in (0, 1, 2):
            continue
        words.append(tokens[i])
    return sentence_postprocess(words)[0]
