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
from datetime import datetime
from pathlib import Path

# OpenAI SDKをインポート（Gemini互換）
try:
    from openai import OpenAI
except ImportError:
    print("\nエラー: openai パッケージがインストールされていません。")
    print("以下のコマンドでインストールしてください:")
    print("  pip install openai")
    sys.exit(1)


# 設定
CONFIG = {
    "model": "gemini-2.5-pro",
}


class Spinner:
    """処理中を示すスピナー"""
    def __init__(self, message="処理中"):
        self.message = message
        self.running = False
        self.thread = None
        self.start_time = None

    def _spin(self):
        chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        idx = 0
        while self.running:
            elapsed = time.time() - self.start_time
            sys.stdout.write(f"\r  {chars[idx]} {self.message}... ({elapsed:.0f}秒経過)")
            sys.stdout.flush()
            idx = (idx + 1) % len(chars)
            time.sleep(0.1)

    def start(self):
        self.running = True
        self.start_time = time.time()
        self.thread = threading.Thread(target=self._spin)
        self.thread.start()

    def stop(self, success=True):
        self.running = False
        if self.thread:
            self.thread.join()
        elapsed = time.time() - self.start_time
        sys.stdout.write("\r" + " " * 70 + "\r")
        sys.stdout.flush()
        if success:
            print(f"  ✓ {self.message} 完了 ({elapsed:.1f}秒)")
        else:
            print(f"  ✗ {self.message} 失敗 ({elapsed:.1f}秒)")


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
            print("1〜20の範囲で入力してください")
        except ValueError:
            print("数字を入力してください")

    # 最小秒数
    while True:
        try:
            min_duration = input("クリップの最小秒数 [例: 15]: ").strip()
            min_duration = int(min_duration)
            if 5 <= min_duration <= 300:
                break
            print("5〜300の範囲で入力してください")
        except ValueError:
            print("数字を入力してください")

    # 最大秒数
    while True:
        try:
            max_duration = input(f"クリップの最大秒数 [例: 60] (最小{min_duration}秒以上): ").strip()
            max_duration = int(max_duration)
            if max_duration >= min_duration and max_duration <= 300:
                break
            print(f"{min_duration}〜300の範囲で入力してください")
        except ValueError:
            print("数字を入力してください")

    print(f"\n→ {num_clips}本のクリップ（{min_duration}〜{max_duration}秒）を作成します\n")

    return num_clips, min_duration, max_duration


def parse_srt_file(srt_path):
    """SRTファイルを読み込んでエントリのリストを返す"""
    print(f"  [LOG] SRTファイル読み込み: {srt_path.name}")

    with open(srt_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # SRTのエントリを抽出
    pattern = r'(\d+)\n(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})\n((?:.*(?:\n|$))+?)(?=\n\d+\n|\Z)'
    matches = re.findall(pattern, content, re.MULTILINE)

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

    print(f"  [OK] 総エントリ数: {len(entries)}")
    return entries


def srt_time_to_seconds(time_str):
    """SRT時間形式を秒に変換"""
    time_str = time_str.replace(',', '.')
    parts = time_str.split(':')
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return hours * 3600 + minutes * 60 + seconds


def seconds_to_timecode(seconds):
    """秒をタイムコード形式に変換"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def build_highlight_prompt(srt_content, num_clips, min_duration, max_duration):
    """盛り上がりポイント抽出用プロンプトを構築"""

    prompt = f"""あなたは歯科矯正の専門家であり、コンテンツクリエイターです。
以下は歯科矯正に関する会議・対談の字幕データです。

この字幕データから、Instagramのショートクリップとして切り出すべき「盛り上がりポイント」を{num_clips}個選んでください。

【選定基準】
- 臨床的に興味深い知見や議論
- 印象的なセリフや名言
- 視聴者の関心を引く話題
- 教育的価値のある内容
- 驚きや発見がある瞬間

【出力形式】
以下のJSON形式で出力してください：

```json
[
  {{
    "clip_number": 1,
    "start_time": "00:05:30.000",
    "end_time": "00:06:15.000",
    "duration_seconds": 45,
    "title": "クリップのタイトル",
    "key_quote": "「印象的なセリフをここに」",
    "reason": "選定理由",
    "highlight_text": "この部分の字幕テキスト要約"
  }},
  ...
]
```

【制約】
- 各クリップは{min_duration}〜{max_duration}秒の長さ
- クリップ同士が重複しないようにする
- 話の途中で切れないよう、文脈を考慮する
- start_timeは話が始まる少し前（2-3秒前）から
- end_timeは話が終わった少し後（1-2秒後）まで

【字幕データ】
{srt_content}

【出力】"""

    return prompt


def build_instagram_prompt(clip_info):
    """Instagram投稿文生成用プロンプトを構築"""

    prompt = f"""以下のショートクリップのInstagram投稿文を作成してください。

【クリップ情報】
タイトル: {clip_info['title']}
印象的なセリフ: {clip_info['key_quote']}
内容要約: {clip_info['highlight_text']}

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


def call_gemini_api(client, prompt, task_name="API呼び出し"):
    """Gemini APIを呼び出し"""
    spinner = Spinner(task_name)
    spinner.start()
    try:
        response = client.chat.completions.create(
            model=CONFIG["model"],
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        spinner.stop(success=True)
        return response.choices[0].message.content
    except Exception as e:
        spinner.stop(success=False)
        print(f"\n  ╔══════════════════════════════════════════════════╗")
        print(f"  ║  ERROR: API呼び出しエラー                        ║")
        print(f"  ╠══════════════════════════════════════════════════╣")
        print(f"  ║  {str(e)[:48]:<48} ║")
        print(f"  ╚══════════════════════════════════════════════════╝\n")
        return None


def parse_highlight_response(response_text):
    """AIの回答からJSONを抽出"""
    # JSONブロックを抽出
    json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response_text)
    if json_match:
        json_str = json_match.group(1)
    else:
        # JSONブロックがない場合は全体をパース試行
        json_str = response_text

    try:
        clips = json.loads(json_str)
        return clips
    except json.JSONDecodeError as e:
        print(f"  [ERROR] JSON解析エラー: {e}")
        return None


def extract_clip_with_ffmpeg(video_path, output_path, start_time, end_time, clip_num):
    """ffmpegでクリップを切り出し"""
    spinner = Spinner(f"クリップ {clip_num} を切り出し中")
    spinner.start()

    try:
        # 秒数に変換
        start_sec = srt_time_to_seconds(start_time)
        end_sec = srt_time_to_seconds(end_time)
        duration = end_sec - start_sec

        cmd = [
            'ffmpeg',
            '-y',  # 上書き
            '-ss', str(start_sec),  # 開始位置
            '-i', str(video_path),  # 入力
            '-t', str(duration),  # 長さ
            '-c:v', 'libx264',  # ビデオコーデック
            '-c:a', 'aac',  # オーディオコーデック
            '-preset', 'fast',
            '-crf', '23',
            str(output_path)
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )

        if result.returncode == 0:
            spinner.stop(success=True)
            return True
        else:
            spinner.stop(success=False)
            print(f"  [ERROR] ffmpeg error: {result.stderr[:200]}")
            return False

    except Exception as e:
        spinner.stop(success=False)
        print(f"  [ERROR] {e}")
        return False


def main():
    """メイン処理"""
    print("=" * 60)
    print("Video Clip Extractor - Gemini AI")
    print("ショートクリップ自動生成ツール")
    print("=" * 60)

    # APIキーの確認
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("\nエラー: 環境変数 GEMINI_API_KEY が設定されていません。")
        print("以下のコマンドで設定してください:")
        print('  export GEMINI_API_KEY="your-api-key-here"')
        sys.exit(1)

    # ffmpegの確認
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("\nエラー: ffmpeg がインストールされていません。")
        print("以下のコマンドでインストールしてください:")
        print("  brew install ffmpeg")
        sys.exit(1)

    # OpenAI クライアントをGemini用に設定
    client = OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    # コマンドライン引数の確認
    if len(sys.argv) < 3:
        print("\n使い方: python3 extract_clips.py <動画ファイル> <SRTファイル>")
        print("\n例:")
        print("  python3 extract_clips.py video.mp4 subtitles.srt")
        print("\nまたは、スクリプト名の後にファイルをドラッグ&ドロップ")
        sys.exit(1)

    video_path = Path(sys.argv[1])
    srt_path = Path(sys.argv[2])

    # ファイル存在確認
    if not video_path.exists():
        print(f"エラー: 動画ファイルが見つかりません: {video_path}")
        sys.exit(1)

    if not srt_path.exists():
        print(f"エラー: SRTファイルが見つかりません: {srt_path}")
        sys.exit(1)

    print(f"\n動画ファイル: {video_path.name}")
    print(f"SRTファイル:  {srt_path.name}")

    # クリップ設定を確認
    num_clips, min_duration, max_duration = ask_clip_settings()

    # 出力フォルダを作成
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = Path(__file__).parent / f"output_{timestamp}"
    output_folder.mkdir(exist_ok=True)
    print(f"出力フォルダ: {output_folder.name}")

    # SRTファイルを読み込む
    print("\n" + "-" * 50)
    print("【ステップ1】SRTファイル解析")
    print("-" * 50)
    entries = parse_srt_file(srt_path)

    # SRT内容を文字列化
    srt_content = "\n".join([
        f"[{e['start']} --> {e['end']}] {e['text']}"
        for e in entries
    ])

    # 盛り上がりポイントを抽出
    print("\n" + "-" * 50)
    print("【ステップ2】Gemini AIで盛り上がりポイントを検出")
    print("-" * 50)

    highlight_prompt = build_highlight_prompt(srt_content, num_clips, min_duration, max_duration)
    highlight_response = call_gemini_api(client, highlight_prompt, "盛り上がりポイント検出")

    if not highlight_response:
        print("エラー: 盛り上がりポイントの検出に失敗しました")
        sys.exit(1)

    clips = parse_highlight_response(highlight_response)
    if not clips:
        print("エラー: 盛り上がりポイントの解析に失敗しました")
        # レスポンスをファイルに保存してデバッグ用
        debug_path = output_folder / "debug_response.txt"
        with open(debug_path, 'w', encoding='utf-8') as f:
            f.write(highlight_response)
        print(f"  デバッグ用レスポンスを保存: {debug_path}")
        sys.exit(1)

    print(f"\n  検出されたクリップ: {len(clips)}個")
    for i, clip in enumerate(clips, 1):
        duration = clip.get('duration_seconds', '?')
        print(f"    {i}. {clip['title']} ({duration}秒)")

    # クリップを切り出し
    print("\n" + "-" * 50)
    print("【ステップ3】ffmpegでクリップを切り出し")
    print("-" * 50)

    for i, clip in enumerate(clips, 1):
        clip_filename = f"clip_{i:02d}_{clip['title'][:20].replace(' ', '_').replace('/', '_')}.mp4"
        clip_path = output_folder / clip_filename

        success = extract_clip_with_ffmpeg(
            video_path,
            clip_path,
            clip['start_time'],
            clip['end_time'],
            i
        )

        if success:
            clip['output_file'] = clip_filename

    # Instagram投稿文を生成
    print("\n" + "-" * 50)
    print("【ステップ4】Instagram投稿文を生成")
    print("-" * 50)

    all_captions = []
    for i, clip in enumerate(clips, 1):
        print(f"\n▶ クリップ {i}: {clip['title']}")

        instagram_prompt = build_instagram_prompt(clip)
        caption = call_gemini_api(client, instagram_prompt, f"投稿文生成 (クリップ{i})")

        if caption:
            clip['instagram_caption'] = caption
            all_captions.append({
                'clip_number': i,
                'title': clip['title'],
                'filename': clip.get('output_file', 'N/A'),
                'caption': caption
            })
        else:
            clip['instagram_caption'] = "(生成失敗)"

        # レート制限対策
        if i < len(clips):
            time.sleep(1)

    # 投稿文をテキストファイルに保存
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

    # クリップ情報をJSONで保存
    info_path = output_folder / "clips_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(clips, f, ensure_ascii=False, indent=2)

    # 完了
    print("\n" + "=" * 60)
    print("処理完了!")
    print("=" * 60)
    print(f"\n出力フォルダ: {output_folder}")
    print(f"\n生成されたファイル:")
    for f in sorted(output_folder.iterdir()):
        size = f.stat().st_size
        if size > 1024 * 1024:
            size_str = f"{size / 1024 / 1024:.1f} MB"
        elif size > 1024:
            size_str = f"{size / 1024:.1f} KB"
        else:
            size_str = f"{size} B"
        print(f"  - {f.name} ({size_str})")

    print(f"\nInstagram投稿文: {captions_path.name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
