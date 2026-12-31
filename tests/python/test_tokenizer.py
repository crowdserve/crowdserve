from crowdserve.tokenizer import Tokenizer

IM_START = 151644


def test_stop_tokens_come_from_generation_config(tokenizer_dir):
    assert Tokenizer(str(tokenizer_dir)).stop_token_ids == {151645, 151643}


def test_encode_decode_round_trip(tokenizer_dir):
    tokenizer = Tokenizer(str(tokenizer_dir))
    text = "The capital of France is"
    ids = tokenizer.encode(text)

    assert all(isinstance(i, int) for i in ids)
    assert tokenizer.decode(ids) == text


def test_apply_chat_adds_template_and_generation_prompt(tokenizer_dir):
    tokenizer = Tokenizer(str(tokenizer_dir))
    ids = tokenizer.apply_chat([{"role": "user", "content": "What is the capital of France?"}])

    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    assert ids.count(IM_START) == 3
    assert tokenizer.decode(ids[-3:]).strip() == "assistant"


def test_decoding_and_encoding_can_change_token_ids(tokenizer_dir):
    tokenizer = Tokenizer(str(tokenizer_dir))
    generated = tokenizer.encode("hel") + tokenizer.encode("lo")
    encoded_again = tokenizer.encode(tokenizer.decode(generated))

    assert tokenizer.decode(generated) == "hello"
    assert encoded_again != generated
    assert tokenizer.decode(encoded_again) == "hello"
