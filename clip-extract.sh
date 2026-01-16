#!/bin/bash
# Video Clip Extractor - ショートクリップ自動生成
# 使い方: ./clip-extract.sh <動画ファイル> <SRTファイル>

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# APIキーの確認
if [ -z "$GEMINI_API_KEY" ]; then
    echo "エラー: GEMINI_API_KEY が設定されていません。"
    echo ""
    echo "以下のコマンドでAPIキーを設定してください："
    echo "  export GEMINI_API_KEY=\"your-api-key\""
    exit 1
fi

# ffmpegの確認
if ! command -v ffmpeg &> /dev/null; then
    echo "エラー: ffmpeg がインストールされていません。"
    echo ""
    echo "以下のコマンドでインストールしてください："
    echo "  brew install ffmpeg"
    exit 1
fi

# 引数の確認
if [ -z "$1" ] || [ -z "$2" ]; then
    echo "使い方: $0 <動画ファイル> <SRTファイル>"
    echo ""
    echo "例: $0 ~/Videos/meeting.mp4 ~/Videos/meeting.srt"
    echo ""
    echo "または、スクリプト名の後に動画とSRTファイルを"
    echo "ドラッグ&ドロップしてください。"
    exit 1
fi

# スクリプトを実行
python3 "$SCRIPT_DIR/extract_clips.py" "$1" "$2"
