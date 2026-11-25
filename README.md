# fatigued-face-space

[![Powered by Kedro](https://img.shields.io/badge/powered_by-kedro-ffc900?logo=kedro)](https://kedro.org)

## Overview

This is your new Kedro project, which was generated using `kedro 1.2.0`.

Take a look at the [Kedro documentation](https://docs.kedro.org) to get started.

## Rules and guidelines

In order to get the best out of the template:

* Don't remove any lines from the `.gitignore` file we provide
* Make sure your results can be reproduced by following a data engineering convention
* Don't commit data to your repository
* Don't commit any credentials or your local configuration to your repository. Keep all your credentials and local configuration in `conf/local/`

## How to install dependencies

Declare any dependencies in `requirements.txt` for `pip` installation.

To install them, run:

```
pip install -r requirements.txt
```

## How to run your Kedro pipeline

You can run your Kedro project with:

```
kedro run
```

## Check an experiment before running it

Run the read-only preflight check from the project root:

```console
kedro check --env=us_2601_v2 --pipeline=v2
```

The command checks that the experiment configuration directory exists, that
`globals.yml` contains a `metadata_file` value, and that the effective
configuration from `conf/base` and `conf/<env>` provides every `params:` input
used by the selected pipeline. For pipelines that use `movie_metadata`, it also
checks that the catalog points to `metadata_<metadata_file>.csv` and that the
file exists. Multiple experiment environments can use the same `metadata_file`.
The `feature_extraction` and `external_csv` pipelines do not require metadata.

Required parameters fail the check when their effective configuration is missing,
is an empty string, or is written without a value (for example, `key:`). An
explicit `key: null` is accepted. Blank values report their source file and line.

The check reports all missing requirements it can identify, returns exit code
`0` on success and `1` on failure, and does not execute pipeline nodes. It does
not inspect metadata contents, source data, or Docker availability.
The former `kedro expt check` command remains available for existing scripts.

To inspect the values and Python types that a pipeline's nodes receive, run:

```console
kedro check params --env=us_2601_peakexpt_home1 --pipeline=v3
kedro check params peak --env=us_2601_peakexpt_home1 --pipeline=v3
kedro check params peak.min_distance_seconds --env=us_2601_peakexpt_home1 --pipeline=v3
```

The optional positional argument selects an exact parameter or its dotted group.
Values come from the merged `conf/base` and `conf/<env>` configuration. Types are
checked against node argument annotations; `int` is compatible with `float`,
while the actual type remains visible. Missing values, mismatches, and parameters
without checkable annotations cause a nonzero exit code. Runtime `kedro run
--params` overrides are not included.

## 選定特徴量のYAML出力と手動採用

`feature_select`（`ext_select`を含む）と、そのv2は最後に
`create_selected_features_map`を実行し、次の場所へ版付きYAMLを保存します。

```text
data/08_fatigue_direction_matches/selected_features_map.yaml/<version>/selected_features_map.yaml
```

`languid`・`tense`のどちらかに`up-match`または`down-match`があれば採用します。
同方向なら`up`または`down`、逆方向なら`change`とし、その他の判定は無視します。
`change`は「疲労時に変化するが、上昇・低下の両方があり得る」を表します。
特徴量数は固定せず、実験結果から決まります。

```yaml
selected_features:
  - id: AU02_trend_mean
    label: AU02 トレンド平均
    tired_dir: up
```

既存の方向一致CSVから、このNodeだけを実行することもできます。
`--load-version`で採用候補となるCSVの版を明示します。

```console
kedro run --env=<experiment> --pipeline=feature_select --nodes=create_selected_features_map --load-version=fatigue_direction_matches:<version>
```

採用済みYAMLは、フィルターとJSON生成が共用する次の1ファイルです。
実験Pipelineからこのファイルを自動更新することはありません。

```text
src/fatigued_face_space/common/selected_features_map.yaml
```

ffspaceのソースチェックアウトで次を実行すると、指定環境のCatalogから
最新の保存済み選定YAMLを読み、検証後に版・特徴量数・上書き先を表示します。
確認に`y`を入力した場合だけ採用済みファイルを上書きします（既定はキャンセル）。
履歴は実験出力側に残ります。実験を再実行するだけでは採用版は変わりません。

```console
kedro set filter --env=<experiment>
```

このコマンドはリポジトリ内のソースファイルを変更します。Docker内で使う場合も
ソースチェックアウトと実験dataをマウントした開発環境で実行してください。
通常の使い捨てKedroコンテナ内にインストールされたファイルを変更する用途ではありません。

`analyze`末尾の`filter_selected_features`は、この固定ファイルだけを読み、
YAMLの順序で`integrated_feature`の列を抽出します。値と動画のインデックス、
欠損値は維持し、`tired_dir`による値の反転・変換はしません。
出力は`filtered_integrated_feature`で、
`data/04_feature/filtered_integrated_feature.parquet/<version>/filtered_integrated_feature.parquet`
に保存します。固定YAMLが未配置・空、ID重複、不正な方向、対象列の不足は
エラーとして通知します。JSONへの変換はこのNodeには含めません。

固定YAMLはPythonパッケージにも含めます。Compose環境ではソースと一緒に
イメージへ組み込まれるため、手動配置・変更後は`fatigue-analysis-kit`直下で
`docker compose build kedro`を実行してください。

## JSONレスポンスだけを生成する

`json_response`は`analyze`から独立したPipelineです。保存済みの
`filtered_integrated_feature`を読み、共通の採用済みYAMLからラベルを付けます。
必ず分析時のParquetの版を指定してください。

```console
kedro run --env=<experiment> --pipeline=json_response --load-versions=filtered_integrated_feature:<version> --params='json_response.analysis_id:request-001,json_response.expected_movie_name:movie.mp4'
```

IDはJSON生成Nodeにだけ渡します。入力が1動画だけであることと、Parquetから復元した
インデックスが期待した動画のstemと一致することを確認してからIDを付けます。
出力は`data/09_json_response/response.json/<version>/response.json`です。
`describe`・`summary.message`・`summary.advise`は当面nullです。
欠損・非数値・非有限値はnullと特徴量別エラーにし、0には置き換えません。
一部のみ有効ならpartial、全件無効ならfailedとして診断情報を残します。
分析全体が途中停止してこのNodeに到達できない場合のエラー応答はAPIが生成します。
`analysis_version`・`parameter_set_id`は`json_response`パラメータで指定でき、
未指定時はnullです。API接続時にはサーバ側の実際の版・設定IDを渡します。

## How to test your Kedro project

Have a look at the file `tests/test_run.py` for instructions on how to write your tests. You can run your tests as follows:

```
pytest
```

You can configure the coverage threshold in your project's `pyproject.toml` file under the `[tool.coverage.report]` section.


## Project dependencies

To see and update the dependency requirements for your project use `requirements.txt`. You can install the project requirements with `pip install -r requirements.txt`.

[Further information about project dependencies](https://docs.kedro.org/en/stable/kedro_project_setup/dependencies.html#project-specific-dependencies)

## How to work with Kedro and notebooks

> Note: Using `kedro jupyter` or `kedro ipython` to run your notebook provides these variables in scope: `context`, 'session', `catalog`, and `pipelines`.
>
> Jupyter, JupyterLab, and IPython are already included in the project requirements by default, so once you have run `pip install -r requirements.txt` you will not need to take any extra steps before you use them.

### Jupyter
To use Jupyter notebooks in your Kedro project, you need to install Jupyter:

```
pip install jupyter
```

After installing Jupyter, you can start a local notebook server:

```
kedro jupyter notebook
```

### JupyterLab
To use JupyterLab, you need to install it:

```
pip install jupyterlab
```

You can also start JupyterLab:

```
kedro jupyter lab
```

### IPython
And if you want to run an IPython session:

```
kedro ipython
```

### How to ignore notebook output cells in `git`
To automatically strip out all output cell contents before committing to `git`, you can use tools like [`nbstripout`](https://github.com/kynan/nbstripout). For example, you can add a hook in `.git/config` with `nbstripout --install`. This will run `nbstripout` before anything is committed to `git`.

> *Note:* Your output cells will be retained locally.

## Package your Kedro project

[Further information about building project documentation and packaging your project](https://docs.kedro.org/en/stable/deploy/package_a_project/#package-an-entire-kedro-project)
