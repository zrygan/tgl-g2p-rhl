from .vocabulary import Vocabulary


def validate_pair(word: str, ipa: str) -> bool:
    if not word or not ipa:
        return False
    if not word.isalpha():
        return False
    return True


def clean_word(word: str) -> str:
    return word.strip().lower()


def clean_ipa(ipa: str) -> list[str]:
    phonemes = ipa.strip().split()
    return phonemes


def clean_and_build_vocabularies(
    pairs: list[tuple[str, str]],
) -> tuple[list[tuple[list[str], list[str]]], Vocabulary, Vocabulary]:
    grapheme_vocab = Vocabulary()
    phoneme_vocab = Vocabulary()
    cleaned_pairs: list[tuple[list[str], list[str]]] = []

    skipped_count = 0

    for word, ipa in pairs:
        if not validate_pair(word, ipa):
            skipped_count += 1
            continue

        clean_w = clean_word(word)
        clean_p = clean_ipa(ipa)

        grapheme_list: list[str] = list(clean_w)

        cleaned_pairs.append((grapheme_list, clean_p))

        grapheme_vocab.add_tokens(grapheme_list)
        phoneme_vocab.add_tokens(clean_p)

    return cleaned_pairs, grapheme_vocab, phoneme_vocab
