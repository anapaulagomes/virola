import marimo

__generated_with = "0.15.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    import marimo as mo
    import numpy as np
    import polars as pl
    import torch
    from transformers import AutoModel

    from vir.adapters import ADAPTERS
    from vir.config import PROCESSED_DATA_DIR
    from vir.db import create_embeddings_table_if_not_exists, insert
    from vir.helpers import get_or_download_model
    from vir.terminologies.encoding import encode_descriptions, load_tokenizer

    return (
        ADAPTERS,
        AutoModel,
        PROCESSED_DATA_DIR,
        create_embeddings_table_if_not_exists,
        encode_descriptions,
        get_or_download_model,
        insert,
        load_tokenizer,
        mo,
        np,
        os,
        pl,
        torch,
    )


@app.cell
def _(mo):
    args = mo.cli_args() if mo.app_meta().mode == "script" else {}
    return (args,)


@app.cell
def _(ADAPTERS, args):
    adapter_name = args.get("adapter", "datasus")
    adapter = ADAPTERS[adapter_name]
    model_name = args.get("model", adapter.default_model)
    terminology_csv_filename = adapter.terminology_csv_filename
    return adapter, adapter_name, model_name, terminology_csv_filename


@app.cell
def _(mo):
    mo.md(
        r"""
    # Embeddings model

    TODO

    - [ ] Evaluate the length of the sentences to define max_length (tokens)

    Notes:

    - ABP008 is duplicated (confirmed in official source: https://integracao.esusab.ufsc.br/ledi/documentacao/estrutura_arquivos/dicionario-fai.html#listaciapcondicaoavaliada). To circunvent this, suffix with numbers was added to it. ABP008-1, ABP008-2.
    """
    )
    return


@app.cell
def _(PROCESSED_DATA_DIR, pl, terminology_csv_filename):
    codes = pl.read_csv(PROCESSED_DATA_DIR / terminology_csv_filename)
    codes
    return (codes,)


@app.cell
def _(torch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return (device,)


@app.cell
def _(
    AutoModel,
    adapter,
    device,
    get_or_download_model,
    load_tokenizer,
    model_name,
    os,
    torch,
):
    tokenizer = load_tokenizer(
        get_or_download_model(model_name), accent_probe_words=adapter.accent_probe_words
    )
    model = AutoModel.from_pretrained(get_or_download_model(model_name))
    model = model.to(device)
    model.eval()  # inference only
    if device == "cpu":
        torch.set_num_threads(max(os.cpu_count() or os.getenv("NUMBER_OF_THREADS"), 2))
    embeddings_dimension = model.config.hidden_size
    return embeddings_dimension, model, tokenizer


@app.cell
def _(embeddings_dimension):
    embeddings_dimension
    return


@app.cell
def _(adapter, device, encode_descriptions, model, tokenizer):
    def encode_batch(sentences):
        return encode_descriptions(
            sentences.to_list(),
            tokenizer=tokenizer,
            model=model,
            pooling=adapter.description_pooling,
            max_tokens=adapter.description_max_tokens,
            device=str(device),
        )

    return (encode_batch,)


@app.cell
def _(codes, encode_batch):
    all_embeddings = encode_batch(codes["description"])
    return (all_embeddings,)


@app.cell
def _(PROCESSED_DATA_DIR, adapter_name, all_embeddings, codes, model_name, pl):
    embeddings_df = pl.concat(
        [codes, pl.DataFrame(all_embeddings, schema=["embedding"])], how="horizontal"
    )
    sidecar_filename = f"medter_{adapter_name}_{model_name.replace('/', '__')}.parquet"
    embeddings_df.write_parquet(PROCESSED_DATA_DIR / sidecar_filename)
    all_embeddings
    return (embeddings_df,)


@app.cell
def _(mo):
    mo.md(r"""## DB""")
    return


@app.cell
def _(embeddings_df):
    embeddings_df
    return


@app.cell
def _(embeddings_df, pl):
    (embeddings_df.group_by(["code", "code_type"]).len().filter(pl.col("len") > 1))
    return


@app.cell
def _(
    create_embeddings_table_if_not_exists,
    embeddings_df,
    insert,
    model_name,
):
    # un-comment to store in the db
    create_embeddings_table_if_not_exists()
    insert(embeddings_df, model_name)
    return


@app.cell
def _(mo):
    if mo.app_meta().mode == "script":
        print("✓ Embeddings database created successfully")
    return


if __name__ == "__main__":
    app.run()
