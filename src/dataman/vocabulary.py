from .constants import (
    END_IDX,
    END_TOKEN,
    PAD_IDX,
    PAD_TOKEN,
    SPECIAL_TOKENS_COUNT,
    START_IDX,
    START_TOKEN,
    UNK_IDX,
    UNK_TOKEN,
)


class Vocabulary:
    def __init__(self) -> None:
        self.token_to_idx: dict[str, int] = {
            PAD_TOKEN: PAD_IDX,
            START_TOKEN: START_IDX,
            END_TOKEN: END_IDX,
            UNK_TOKEN: UNK_IDX,
        }
        self.idx_to_token: dict[int, str] = {v: k for k, v in self.token_to_idx.items()}
        self.vocab_size: int = SPECIAL_TOKENS_COUNT

    def add_token(self, token: str) -> None:
        if token not in self.token_to_idx:
            idx = self.vocab_size
            self.token_to_idx[token] = idx
            self.idx_to_token[idx] = token
            self.vocab_size += 1

    def add_tokens(self, tokens: list[str]) -> None:
        for token in tokens:
            self.add_token(token)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.token_to_idx.get(token, UNK_IDX) for token in tokens]

    def decode(self, indices: list[int]) -> list[str]:
        return [self.idx_to_token.get(idx, UNK_TOKEN) for idx in indices]

    def __len__(self) -> int:
        return self.vocab_size

    def __contains__(self, token: str) -> bool:
        return token in self.token_to_idx
