#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video Clip Extractor - Gemini AI で盛り上がりポイントを検出してショートクリップを生成

使い方: python3 extract_clips.py <動画ファイル> <SRTファイル>
環境変数: GEMINI_API_KEY にAPIキーを設定
"""

import os
import sys
import re
import json
import time
import subprocess
import threading
import signal
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

# OpenAI SDKをインポート（Gemini互換）
try:
    from openai import OpenAI
except ImportError:
    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║  ERROR: openai パッケージがインストールされていません     ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║  pip install openai                                      ║")
    print("╚══════════════════════════════════════════════════════════╝")
    sys.exit(1)


# 設定
CONFIG = {
    "model": "gemini-2.5-pro",
    "api_timeout": 180,       # API呼び出しのタイムアウト（秒）
    "ffmpeg_timeout": 300,    # ffmpegのタイムアウト（秒）
    "max_retries": 2,         # リトライ回数
    "retry_delay": 3,         # リトライ間隔（秒）
}


class ProgressTracker:
    """全体の進捗を追跡"""
    def __init__(self, total_steps):
        self.total_steps = total_steps
        self.current_step = 0
        self.start_time = time.time()
        self.errors = []

    def next_step(self, step_name):
        self.current_step += 1
        elapsed = time.time() - self.start_time
        print(f"\n{'='*60}")
        print(f"【ステップ {self.current_step}/{self.total_steps}】{step_name}")
        print(f"  経過時間: {elapsed:.0f}秒")
        print('='*60)

    def add_error(self, error_msg):
        self.errors.append({
            'time': datetime.now().strftime('%H:%M:%S'),
            'message': error_msg
        })
        print(f"\n  ⚠️  エラー記録: {error_msg}")

    def summary(self):
        elapsed = time.time() - self.start_time
        print(f"\n{'='*60}")
        print(f"処理サマリー")
        print(f"{'='*60}")
        print(f"  総処理時間: {elapsed:.0f}秒 ({elapsed/60:.1f}分)")
        print(f"  エラー数: {len(self.errors)}")
        if self.errors:
            print(f"\n  エラー一覧:")
            for err in self.errors:
                print(f"    [{err['time']}] {err['message']}")


class Spinner:
    """処理中を示すスピナー（タイムアウト警告付き）"""
    def __init__(self, message="処理中", warn_after=60):
        self.message = message
        self.running = False
        self.thread = None
        self.start_time = None
        self.warn_after = warn_after
        self.warned = False

    def _spin(self):
        chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        idx = 0
        while self.running:
            elapsed = time.time() - self.start_time

            # 長時間経過の警告
            if elapsed > self.warn_after and not self.warned:
                self.warned = True
                sys.stdout.write(f"\r" + " " * 80 + "\r")
                print(f"  ⚠️  {self.warn_after}秒以上経過中... まだ処理中です")

            status = "⚠️ " if elapsed > self.warn_after else ""
            sys.stdout.write(f"\r  {chars[idx]} {status}{self.message}... ({elapsed:.0f}秒経過)")
            sys.stdout.flush()
            idx = (idx + 1) % len(chars)
            time.sleep(0.1)

    def start(self):
        self.running = True
        self.start_time = time.time()
        self.warned = False
        self.thread = threading.Thread(target=self._spin)
        self.thread.start()

    def stop(self, success=True, message=None):
        self.running = False
        if self.thread:
            self.thread.join()
        elapsed = time.time() - self.start_time
        sys.stdout.write("\r" + " " * 80 + "\r")
        sys.stdout.flush()

        display_msg = message if message else self.message
        if success:
            print(f"  ✓ {display_msg} 完了 ({elapsed:.1f}秒)")
        else:
            print(f"  ✗ {display_msg} 失敗 ({elapsed:.1f}秒)")

        return elapsed


def print_error_box(title, message, suggestion=None):
    """エラーを目立つボックスで表示"""
    print(f"\n  ╔{'═'*56}╗")
    print(f"  ║  🚨 {title:<51} ║")
    print(f"  ╠{'═'*56}╣")

    # メッセージを複数行に分割
    words = message.split()
    lines = []
    current_line = ""
    for word in words:
        if len(current_line) + len(word) + 1 <= 52:
            current_line += (" " if current_line else "") + word
        else:
            lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)

    for line in lines:
        print(f"  ║  {line:<52} ║")

    if suggestion:
        print(f"  ╠{'═'*56}╣")
        print(f"  ║  💡 {suggestion:<51} ║")

    print(f"  ╚{'═'*56}╝\n")


def ask_clip_settings():
    """クリップ設定を確認"""
    print("\n" + "=" * 50)
    print("ショートクリップの設定")
    print("=" * 50)

    # クリップ数
    while True:
        try:
            num_clips = input("\n何本のクリップを作成しますか？ [1-20]: ").strip()
            num_clips = int(num_clips)
            if 1 <= num_clips <= 20:
                break
            print("  ⚠️  1〜20の範囲で入力してください")
        except ValueError:
            print("  ⚠️  数字を入力してください")

    # 最小秒数
    while True:
        try:
            min_duration = input("クリップの最小秒数 [例: 15]: ").strip()
            min_duration = int(min_duration)
            if 5 <= min_duration <= 300:
                break
            print("  ⚠️  5〜300の範囲で入力してください")
        except ValueError:
            print("  ⚠️  数字を入力してください")

    # 最大秒数
    while True:
        try:
            max_duration = input(f"クリップの最大秒数 [例: 60] (最小{min_duration}秒以上): ").strip()
            max_duration = int(max_duration)
            if max_duration >= min_duration and max_duration <= 300:
                break
            print(f"  ⚠️  {min_duration}〜300の範囲で入力してください")
        except ValueError:
            print("  ⚠️  数字を入力してください")

    print(f"\n  ✓ 設定完了: {num_clips}本のクリップ（{min_duration}〜{max_duration}秒）")

    return num_clips, min_duration, max_duration


def parse_srt_file(srt_path):
    """SRTファイルを読み込んでエントリのリストを返す"""
    print(f"  📄 ファイル: {srt_path.name}")

    try:
        with open(srt_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print_error_box("ファイル読み込みエラー", str(e))
        return None

    # SRTのエントリを抽出
    pattern = r'(\d+)\n(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})\n((?:.*(?:\n|$))+?)(?=\n\d+\n|\Z)'
    matches = re.findall(pattern, content, re.MULTILINE)

    if not matches:
        print_error_box("SRT解析エラー", "字幕エントリが見つかりませんでした", "SRTファイルの形式を確認してください")
        return None

    entries = []
    for index, start, end, text in matches:
        text = text.strip()
        if text:
            entries.append({
                'index': int(index),
                'start': start.replace(',', '.'),
                'end': end.replace(',', '.'),
                'text': text
            })

    print(f"  ✓ 総エントリ数: {len(entries)}")

    # 動画の長さを推定
    if entries:
        last_time = entries[-1]['end']
        print(f"  ✓ 動画長さ（推定）: {last_time}")

    return entries


def srt_time_to_seconds(time_str):
    """SRT時間形式を秒に変換"""
    time_str = time_str.replace(',', '.')
    parts = time_str.split(':')
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return hours * 3600 + minutes * 60 + seconds


def build_highlight_prompt(srt_content, num_clips, min_duration, max_duration):
    """盛り上がりポイント抽出用プロンプトを構築"""

    prompt = f"""# 役割
あなたは矯正歯科を専門とする熟練の歯科医師であり、同時に優れた臨床教育コンテンツのエディターです。
提供されるSRT（字幕）データから、歯科医師向けのショート動画（Instagram用）として最も価値の高い場面を{num_clips}本分、抽出してください。

# 抽出の優先基準（重要度の高い順）
1. **臨床的な「気づき」や「コツ」**: 熟練医ならではの勘所や、教科書には載っていない実践的なテクニックが語られている場面。
2. **意思決定のプロセス**: 診断の根拠、治療計画の選択理由（なぜその設計・装置を選んだのか）が明確に言語化されている場面。
3. **即効性のある知見**: 明日の臨床からすぐに使える具体的な考え方や手技。
4. **専門家同士の共鳴**: 臨床的な議論が深まり、参加者が「なるほど」「確かに」と強く同意している場面、または高度な技術論で盛り上がり（笑いも含め）が起きている場面。

# 除外する項目（徹底して削除してください）
- 自己紹介、挨拶、登壇者の経歴紹介。
- 「声は聞こえますか？」「画面共有が見えますか？」といった事務的なやり取り。
- 本題に関わりのない世間話や雑談。
- 内容が薄く、具体的な学びが得られない冗長な解説。

# 出力形式
以下のJSON形式で**必ず**出力してください：

```json
[
  {{
    "clip_number": 1,
    "start_time": "00:05:30.000",
    "end_time": "00:06:15.000",
    "duration_seconds": 45,
    "title": "クリップのタイトル（簡潔に）",
    "key_quote": "「印象的なセリフをここに」",
    "reason": "選定理由（なぜこの場面が価値があるか）",
    "highlight_text": "この部分の字幕テキスト要約"
  }}
]
```

# 制約
- 各クリップは **{min_duration}〜{max_duration}秒** の長さ
- クリップ同士が **重複しない** ようにする
- 話の途中で切れないよう、**文脈を考慮** する
- start_timeは話が始まる少し前（2-3秒前）から
- end_timeは話が終わった少し後（1-2秒後）まで
- **必ず{num_clips}本** 抽出すること

# 字幕データ
{srt_content}

# 出力（JSONのみ、説明不要）"""

    return prompt


def build_instagram_prompt(clip_info):
    """Instagram投稿文生成用プロンプトを構築"""

    prompt = f"""以下のショートクリップのInstagram投稿文を作成してください。

【クリップ情報】
タイトル: {clip_info['title']}
印象的なセリフ: {clip_info['key_quote']}
内容要約: {clip_info['highlight_text']}
選定理由: {clip_info.get('reason', '')}

【トーン】
- 煽らない、静的だが熱意のある文章
- 学術的かつ実践的な視点
- 端折りすぎないが、シンプルでわかりやすい文章

【構成】
- 動画内の印象的なセリフを引用（「」で明示）
- そのセリフの臨床的意義や背景を簡潔に解説
- 臨床家が「なるほど」と思える気づきを提示
- 3-5行程度、読みやすい長さ

【ハッシュタグ】
- 歯科矯正関連の専門的なハッシュタグ
- 臨床家コミュニティで使われるタグ
- 5個程度

【投稿文フォーマット】
「○○○○」

[2-3行の解説文。臨床的視点からの考察や、
この知見がどう実践に活かせるかを記述]

#歯科矯正 #矯正歯科 #orthodontics #臨床 #歯科医師

【出力】
投稿文のみを出力してください（説明不要）"""

    return prompt


def call_gemini_api_with_timeout(client, prompt, task_name="API呼び出し", timeout=None):
    """Gemini APIを呼び出し（タイムアウト付き）"""
    if timeout is None:
        timeout = CONFIG["api_timeout"]

    spinner = Spinner(task_name, warn_after=60)
    spinner.start()

    result = {"response": None, "error": None}

    def api_call():
        try:
            response = client.chat.completions.create(
                model=CONFIG["model"],
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            result["response"] = response.choices[0].message.content
        except Exception as e:
            result["error"] = str(e)

    # スレッドでAPI呼び出し
    thread = threading.Thread(target=api_call)
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        # タイムアウト
        spinner.stop(success=False, message=f"{task_name} (タイムアウト {timeout}秒)")
        print_error_box(
            "API タイムアウト",
            f"API呼び出しが{timeout}秒以上応答しませんでした",
            "ネットワーク接続を確認するか、後でリトライしてください"
        )
        return None

    if result["error"]:
        spinner.stop(success=False)
        print_error_box("API エラー", result["error"])
        return None

    spinner.stop(success=True)
    return result["response"]


def call_gemini_api_with_retry(client, prompt, task_name="API呼び出し", tracker=None):
    """リトライ機能付きAPI呼び出し"""
    max_retries = CONFIG["max_retries"]

    for attempt in range(max_retries + 1):
        if attempt > 0:
            print(f"  🔄 リトライ {attempt}/{max_retries}...")
            time.sleep(CONFIG["retry_delay"])

        response = call_gemini_api_with_timeout(client, prompt, task_name)

        if response:
            return response

        if tracker:
            tracker.add_error(f"{task_name}: 試行 {attempt + 1} 失敗")

    return None


def parse_highlight_response(response_text, tracker=None):
    """AIの回答からJSONを抽出"""
    if not response_text:
        return None

    # JSONブロックを抽出
    json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response_text)
    if json_match:
        json_str = json_match.group(1)
    else:
        # JSONブロックがない場合、配列を探す
        array_match = re.search(r'\[\s*\{[\s\S]*\}\s*\]', response_text)
        if array_match:
            json_str = array_match.group(0)
        else:
            json_str = response_text

    try:
        clips = json.loads(json_str)
        if not isinstance(clips, list):
            raise ValueError("JSONが配列形式ではありません")
        if len(clips) == 0:
            raise ValueError("クリップが0件です")

        # 必須フィールドのチェック
        required_fields = ['start_time', 'end_time', 'title']
        for i, clip in enumerate(clips):
            missing = [f for f in required_fields if f not in clip]
            if missing:
                print(f"  ⚠️  クリップ{i+1}: 不足フィールド {missing}")
                # デフォルト値を設定
                if 'title' not in clip:
                    clip['title'] = f"クリップ{i+1}"
                if 'key_quote' not in clip:
                    clip['key_quote'] = ""
                if 'highlight_text' not in clip:
                    clip['highlight_text'] = ""

        return clips

    except json.JSONDecodeError as e:
        print_error_box("JSON解析エラー", f"位置 {e.pos}: {e.msg}")
        if tracker:
            tracker.add_error(f"JSON解析失敗: {e.msg}")
        return None
    except ValueError as e:
        print_error_box("データ形式エラー", str(e))
        if tracker:
            tracker.add_error(f"データ形式エラー: {e}")
        return None


def extract_clip_with_ffmpeg(video_path, output_path, start_time, end_time, clip_num, tracker=None):
    """ffmpegでクリップを切り出し（タイムアウト付き）"""
    spinner = Spinner(f"クリップ {clip_num} を切り出し中", warn_after=60)
    spinner.start()

    try:
        # 秒数に変換
        start_sec = srt_time_to_seconds(start_time)
        end_sec = srt_time_to_seconds(end_time)
        duration = end_sec - start_sec

        if duration <= 0:
            spinner.stop(success=False)
            print_error_box("タイムコードエラー", f"開始時間が終了時間より後です: {start_time} -> {end_time}")
            if tracker:
                tracker.add_error(f"クリップ{clip_num}: タイムコードエラー")
            return False

        cmd = [
            'ffmpeg',
            '-y',
            '-ss', str(start_sec),
            '-i', str(video_path),
            '-t', str(duration),
            '-c:v', 'libx264',
            '-c:a', 'aac',
            '-preset', 'fast',
            '-crf', '23',
            '-loglevel', 'error',
            str(output_path)
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=CONFIG["ffmpeg_timeout"]
        )

        if result.returncode == 0:
            # ファイルサイズ確認
            if output_path.exists():
                size = output_path.stat().st_size
                if size < 1000:  # 1KB未満は失敗とみなす
                    spinner.stop(success=False)
                    print_error_box("出力ファイルエラー", "生成されたファイルが小さすぎます")
                    if tracker:
                        tracker.add_error(f"クリップ{clip_num}: 出力ファイルが小さすぎる")
                    return False

                size_str = f"{size/1024/1024:.1f}MB" if size > 1024*1024 else f"{size/1024:.0f}KB"
                spinner.stop(success=True, message=f"クリップ {clip_num} ({duration:.0f}秒, {size_str})")
                return True
            else:
                spinner.stop(success=False)
                print_error_box("出力ファイルエラー", "ファイルが生成されませんでした")
                return False
        else:
            spinner.stop(success=False)
            error_msg = result.stderr[:200] if result.stderr else "不明なエラー"
            print_error_box("ffmpeg エラー", error_msg)
            if tracker:
                tracker.add_error(f"クリップ{clip_num}: ffmpegエラー")
            return False

    except subprocess.TimeoutExpired:
        spinner.stop(success=False)
        print_error_box("ffmpeg タイムアウト", f"{CONFIG['ffmpeg_timeout']}秒以上かかっています")
        if tracker:
            tracker.add_error(f"クリップ{clip_num}: ffmpegタイムアウト")
        return False
    except Exception as e:
        spinner.stop(success=False)
        print_error_box("予期せぬエラー", str(e))
        if tracker:
            tracker.add_error(f"クリップ{clip_num}: {e}")
        return False


def main():
    """メイン処理"""
    print("\n" + "=" * 60)
    print("  🎬 Video Clip Extractor - Gemini AI")
    print("  ショートクリップ自動生成ツール")
    print("=" * 60)

    # APIキーの確認
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print_error_box(
            "環境変数エラー",
            "GEMINI_API_KEY が設定されていません",
            "export GEMINI_API_KEY='your-key' を実行してください"
        )
        sys.exit(1)
    print("  ✓ GEMINI_API_KEY: 設定済み")

    # ffmpegの確認
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            # バージョン情報の1行目を取得
            version_line = result.stdout.split('\n')[0] if result.stdout else "不明"
            print(f"  ✓ ffmpeg: {version_line[:50]}")
        else:
            raise Exception("ffmpegの実行に失敗")
    except Exception as e:
        print_error_box(
            "ffmpeg エラー",
            "ffmpeg がインストールされていないか、実行できません",
            "brew install ffmpeg を実行してください"
        )
        sys.exit(1)

    # OpenAI クライアントをGemini用に設定
    client = OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    # コマンドライン引数の確認
    if len(sys.argv) < 3:
        print("\n" + "-" * 60)
        print("使い方: python3 extract_clips.py <動画> <SRT>")
        print("-" * 60)
        print("\n例:")
        print("  python3 extract_clips.py video.mp4 subtitles.srt")
        print("\nまたは、clip-extract コマンドでファイルをドラッグ&ドロップ:")
        print("  clip-extract [動画をドラッグ] [SRTをドラッグ]")
        sys.exit(1)

    video_path = Path(sys.argv[1])
    srt_path = Path(sys.argv[2])

    # ファイル存在確認
    if not video_path.exists():
        print_error_box("ファイルエラー", f"動画ファイルが見つかりません: {video_path.name}")
        sys.exit(1)

    if not srt_path.exists():
        print_error_box("ファイルエラー", f"SRTファイルが見つかりません: {srt_path.name}")
        sys.exit(1)

    # ファイル情報表示
    video_size = video_path.stat().st_size / (1024 * 1024)
    print(f"\n  📹 動画: {video_path.name} ({video_size:.1f} MB)")
    print(f"  📄 SRT:  {srt_path.name}")

    # クリップ設定を確認
    num_clips, min_duration, max_duration = ask_clip_settings()

    # 進捗トラッカー初期化（ステップ数: SRT解析、盛り上がり検出、ffmpeg、Instagram投稿文）
    tracker = ProgressTracker(total_steps=4)

    # 出力フォルダを作成
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = Path(__file__).parent / f"output_{timestamp}"
    output_folder.mkdir(exist_ok=True)
    print(f"\n  📁 出力フォルダ: {output_folder.name}")

    # ===== ステップ1: SRTファイル解析 =====
    tracker.next_step("SRTファイル解析")
    entries = parse_srt_file(srt_path)

    if not entries:
        print_error_box("処理中断", "SRTファイルの解析に失敗しました")
        tracker.summary()
        sys.exit(1)

    # SRT内容を文字列化
    srt_content = "\n".join([
        f"[{e['start']} --> {e['end']}] {e['text']}"
        for e in entries
    ])

    # ===== ステップ2: 盛り上がりポイント検出 =====
    tracker.next_step("Gemini AIで盛り上がりポイントを検出")

    print(f"  📊 字幕データサイズ: {len(srt_content):,} 文字")
    print(f"  🎯 抽出目標: {num_clips}本 ({min_duration}〜{max_duration}秒)")

    highlight_prompt = build_highlight_prompt(srt_content, num_clips, min_duration, max_duration)
    highlight_response = call_gemini_api_with_retry(
        client,
        highlight_prompt,
        "盛り上がりポイント検出",
        tracker
    )

    if not highlight_response:
        print_error_box("処理中断", "盛り上がりポイントの検出に失敗しました")
        tracker.summary()
        sys.exit(1)

    clips = parse_highlight_response(highlight_response, tracker)

    if not clips:
        # デバッグ用にレスポンスを保存
        debug_path = output_folder / "debug_response.txt"
        with open(debug_path, 'w', encoding='utf-8') as f:
            f.write(highlight_response)
        print(f"  💾 デバッグ用レスポンスを保存: {debug_path.name}")
        print_error_box("処理中断", "盛り上がりポイントの解析に失敗しました")
        tracker.summary()
        sys.exit(1)

    print(f"\n  ✓ 検出されたクリップ: {len(clips)}個")
    print(f"\n  {'─'*55}")
    for i, clip in enumerate(clips, 1):
        duration = clip.get('duration_seconds', '?')
        title = clip.get('title', 'タイトルなし')[:35]
        print(f"  {i}. [{duration:>3}秒] {title}")
    print(f"  {'─'*55}")

    # ===== ステップ3: ffmpegでクリップ切り出し =====
    tracker.next_step("ffmpegでクリップを切り出し")

    success_count = 0
    fail_count = 0

    for i, clip in enumerate(clips, 1):
        # ファイル名をサニタイズ
        safe_title = re.sub(r'[^\w\s\-]', '', clip.get('title', ''))[:20].strip().replace(' ', '_')
        if not safe_title:
            safe_title = f"clip"
        clip_filename = f"clip_{i:02d}_{safe_title}.mp4"
        clip_path = output_folder / clip_filename

        print(f"\n  ▶ クリップ {i}/{len(clips)}: {clip.get('title', '')[:30]}")
        print(f"    {clip['start_time']} → {clip['end_time']}")

        success = extract_clip_with_ffmpeg(
            video_path,
            clip_path,
            clip['start_time'],
            clip['end_time'],
            i,
            tracker
        )

        if success:
            clip['output_file'] = clip_filename
            success_count += 1
        else:
            clip['output_file'] = None
            fail_count += 1

    print(f"\n  📊 結果: 成功 {success_count}/{len(clips)}, 失敗 {fail_count}/{len(clips)}")

    # ===== ステップ4: Instagram投稿文を生成 =====
    tracker.next_step("Instagram投稿文を生成")

    all_captions = []
    for i, clip in enumerate(clips, 1):
        if not clip.get('output_file'):
            print(f"\n  ⏭️  クリップ {i}: スキップ（動画生成失敗）")
            continue

        print(f"\n  ▶ クリップ {i}/{len(clips)}: {clip.get('title', '')[:30]}")

        instagram_prompt = build_instagram_prompt(clip)
        caption = call_gemini_api_with_retry(
            client,
            instagram_prompt,
            f"投稿文生成",
            tracker
        )

        if caption:
            clip['instagram_caption'] = caption
            all_captions.append({
                'clip_number': i,
                'title': clip.get('title', ''),
                'filename': clip.get('output_file', 'N/A'),
                'caption': caption
            })
            print(f"  ✓ 投稿文生成完了")
        else:
            clip['instagram_caption'] = "(生成失敗)"
            print(f"  ✗ 投稿文生成失敗")

        # レート制限対策
        if i < len(clips):
            time.sleep(1)

    # 投稿文をテキストファイルに保存
    if all_captions:
        captions_path = output_folder / "instagram_captions.txt"
        with open(captions_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("Instagram 投稿文一覧\n")
            f.write(f"生成日時: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")

            for cap in all_captions:
                f.write("-" * 60 + "\n")
                f.write(f"【クリップ {cap['clip_number']}】{cap['title']}\n")
                f.write(f"ファイル: {cap['filename']}\n")
                f.write("-" * 60 + "\n")
                f.write(f"{cap['caption']}\n\n")

        print(f"\n  ✓ 投稿文保存: {captions_path.name}")

    # クリップ情報をJSONで保存
    info_path = output_folder / "clips_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(clips, f, ensure_ascii=False, indent=2)

    # ===== 処理完了 =====
    tracker.summary()

    print(f"\n{'='*60}")
    print(f"  🎉 処理完了!")
    print(f"{'='*60}")
    print(f"\n  📁 出力フォルダ: {output_folder}")
    print(f"\n  生成されたファイル:")

    for f in sorted(output_folder.iterdir()):
        size = f.stat().st_size
        if size > 1024 * 1024:
            size_str = f"{size / 1024 / 1024:.1f} MB"
        elif size > 1024:
            size_str = f"{size / 1024:.1f} KB"
        else:
            size_str = f"{size} B"

        icon = "🎬" if f.suffix == '.mp4' else "📄"
        print(f"    {icon} {f.name} ({size_str})")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()
