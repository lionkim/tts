# Copyright (c) 2024 Alibaba Inc
# CosyVoice3 FastAPI Demo Server - Streaming Version
# 한국어 웹 데모 서버 (스트리밍 지원)

import os
import sys
import argparse
import logging
import io
import tempfile
import uuid
import time
import struct
from pathlib import Path

logging.getLogger('matplotlib').setLevel(logging.WARNING)

from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
import soundfile as sf

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)
sys.path.append('{}/third_party/Matcha-TTS'.format(ROOT_DIR))

from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.common import set_all_random_seed

app = FastAPI(title="CosyVoice3 데모", description="CosyVoice3 음성 합성 데모 서버 (스트리밍)")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# 전역 변수
cosyvoice = None
SAMPLE_RATE = 22050
TEMP_DIR = tempfile.mkdtemp()


def generate_audio_bytes_non_stream(model_output):
    """모델 출력을 오디오 바이트로 변환 (비스트리밍)"""
    audio_list = []
    for i in model_output:
        audio_list.append(i['tts_speech'].numpy().flatten())
    
    if audio_list:
        audio = np.concatenate(audio_list)
        buffer = io.BytesIO()
        sf.write(buffer, audio, cosyvoice.sample_rate, format='WAV')
        buffer.seek(0)
        return buffer
    return None


def generate_streaming_audio(model_output, sample_rate):
    """
    스트리밍 오디오 생성기
    첫 청크에 WAV 헤더를 포함하고, 이후에는 PCM 데이터만 전송
    """
    is_first_chunk = True
    total_samples = 0
    
    for chunk in model_output:
        audio_data = chunk['tts_speech'].numpy().flatten()
        total_samples += len(audio_data)
        
        # float32 -> int16 변환
        audio_int16 = (audio_data * 32767).astype(np.int16)
        
        if is_first_chunk:
            # 첫 청크: WAV 헤더 포함 (스트리밍용으로 큰 크기 지정)
            # 나중에 실제 크기로 업데이트할 수 없으므로, 충분히 큰 값 사용
            header = create_wav_header(sample_rate, 2, 16, 0xFFFFFFFF)
            yield header + audio_int16.tobytes()
            is_first_chunk = False
        else:
            yield audio_int16.tobytes()


def create_wav_header(sample_rate, num_channels, bits_per_sample, data_size):
    """WAV 파일 헤더 생성"""
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    
    header = struct.pack('<4sI4s', b'RIFF', data_size + 36, b'WAVE')
    header += struct.pack('<4sIHHIIHH', b'fmt ', 16, 1, num_channels, 
                          sample_rate, byte_rate, block_align, bits_per_sample)
    header += struct.pack('<4sI', b'data', data_size)
    return header


def generate_pcm_chunks(model_output):
    """
    PCM 청크 생성기 (스트리밍용)
    첫 청크 앞에 4바이트 샘플레이트 정보 포함
    """
    is_first = True
    for chunk in model_output:
        audio_data = chunk['tts_speech'].numpy().flatten()
        # float32 -> int16
        audio_int16 = (audio_data * 32767).astype(np.int16)
        
        if is_first:
            # 첫 청크: 샘플레이트 정보 (4바이트) + PCM 데이터
            sample_rate_bytes = struct.pack('<I', cosyvoice.sample_rate)
            yield sample_rate_bytes + audio_int16.tobytes()
            is_first = False
        else:
            yield audio_int16.tobytes()


def validate_audio_file(filename: str) -> bool:
    """오디오 파일 확장자 검증"""
    valid_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac'}
    ext = os.path.splitext(filename.lower())[1]
    return ext in valid_extensions


@app.get("/")
async def root():
    """메인 페이지"""
    return FileResponse(os.path.join(ROOT_DIR, "demo_static", "index.html"))


@app.get("/api/speakers")
async def get_speakers():
    """사용 가능한 화자 목록 반환"""
    spks = cosyvoice.list_available_spks()
    return JSONResponse({"speakers": spks})


@app.get("/api/sample_rate")
async def get_sample_rate():
    """샘플레이트 반환"""
    return JSONResponse({"sample_rate": cosyvoice.sample_rate})


@app.post("/api/zero_shot")
async def inference_zero_shot(
    tts_text: str = Form(..., description="합성할 텍스트"),
    prompt_text: str = Form(..., description="프롬프트 음성의 텍스트"),
    prompt_wav: UploadFile = File(..., description="프롬프트 음성 파일 (WAV)"),
    stream: bool = Form(default=True, description="스트리밍 모드"),
    seed: int = Form(default=0, description="랜덤 시드 (0=랜덤, 그 외=고정)")
):
    """
    제로샷 음성 복제 (스트리밍 지원)
    """
    # 시드 설정 (0이면 랜덤, 그 외에는 고정)
    if seed != 0:
        set_all_random_seed(seed)
        print(f"[DEBUG] Seed set to: {seed}")
    
    # 파일 형식 검증
    if not validate_audio_file(prompt_wav.filename):
        raise HTTPException(
            status_code=400, 
            detail=f"지원하지 않는 파일 형식입니다: {prompt_wav.filename}. WAV, MP3 등 오디오 파일만 업로드하세요."
        )
    
    temp_wav_path = None
    try:
        import traceback
        
        # 프롬프트 음성을 임시 파일로 저장
        print(f"[DEBUG] Loading prompt wav file: {prompt_wav.filename}")
        temp_wav_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}.wav")
        with open(temp_wav_path, "wb") as f:
            content = await prompt_wav.read()
            f.write(content)
        
        # prompt_text에 시스템 프롬프트 추가 (CosyVoice3 형식)
        if not prompt_text.startswith("You are a helpful assistant"):
            prompt_text = f"You are a helpful assistant.<|endofprompt|>{prompt_text}"
        
        print(f"[DEBUG] Stream mode: {stream}")
        print(f"[DEBUG] TTS text: {tts_text}")
        
        # 스트리밍 모드
        if stream:
            def streaming_generator():
                try:
                    model_output = cosyvoice.inference_zero_shot(
                        tts_text, 
                        prompt_text, 
                        temp_wav_path,
                        stream=True
                    )
                    yield from generate_pcm_chunks(model_output)
                finally:
                    if temp_wav_path and os.path.exists(temp_wav_path):
                        os.remove(temp_wav_path)
            
            return StreamingResponse(
                streaming_generator(),
                media_type="application/octet-stream",
                headers={
                    "X-Streaming": "true",
                    "X-Sample-Rate": str(cosyvoice.sample_rate)
                }
            )
        else:
            # 비스트리밍 모드
            model_output = cosyvoice.inference_zero_shot(
                tts_text, 
                prompt_text, 
                temp_wav_path,
                stream=False
            )
            
            audio_buffer = generate_audio_bytes_non_stream(model_output)
            
            if os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)
            
            if audio_buffer:
                return StreamingResponse(
                    audio_buffer,
                    media_type="audio/wav",
                    headers={"Content-Disposition": "attachment; filename=zero_shot.wav"}
                )
            raise HTTPException(status_code=500, detail="음성 생성 실패")
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        if temp_wav_path and os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/cross_lingual")
async def inference_cross_lingual(
    tts_text: str = Form(..., description="합성할 텍스트"),
    prompt_text: str = Form(default="", description="프롬프트 음성의 텍스트 (선택)"),
    prompt_wav: UploadFile = File(..., description="프롬프트 음성 파일 (WAV)"),
    stream: bool = Form(default=True, description="스트리밍 모드"),
    seed: int = Form(default=0, description="랜덤 시드 (0=랜덤, 그 외=고정)")
):
    """
    세밀한 제어 모드 (스트리밍 지원)
    - 프롬프트 텍스트가 있으면: zero_shot 방식 (음성 특성 더 정확히 복제)
    - 프롬프트 텍스트가 없으면: cross_lingual 방식
    """
    # 시드 설정
    if seed != 0:
        set_all_random_seed(seed)
        print(f"[DEBUG] Seed set to: {seed}")
    
    # 파일 형식 검증
    if not validate_audio_file(prompt_wav.filename):
        raise HTTPException(
            status_code=400, 
            detail=f"지원하지 않는 파일 형식입니다: {prompt_wav.filename}. WAV, MP3 등 오디오 파일만 업로드하세요."
        )
    
    temp_wav_path = None
    try:
        import traceback
        
        temp_wav_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}.wav")
        with open(temp_wav_path, "wb") as f:
            content = await prompt_wav.read()
            f.write(content)
        
        # 프롬프트 텍스트가 있으면 zero_shot 방식 사용 (한국어 특성 유지)
        use_zero_shot = prompt_text and prompt_text.strip()
        
        if use_zero_shot:
            # CosyVoice3 형식으로 프롬프트 텍스트 포맷팅
            if not prompt_text.startswith("You are a helpful assistant"):
                prompt_text = f"You are a helpful assistant.<|endofprompt|>{prompt_text}"
            
            if stream:
                def streaming_generator():
                    try:
                        model_output = cosyvoice.inference_zero_shot(
                            tts_text, 
                            prompt_text,
                            temp_wav_path,
                            stream=True
                        )
                        yield from generate_pcm_chunks(model_output)
                    finally:
                        if temp_wav_path and os.path.exists(temp_wav_path):
                            os.remove(temp_wav_path)
                
                return StreamingResponse(
                    streaming_generator(),
                    media_type="application/octet-stream",
                    headers={
                        "X-Streaming": "true",
                        "X-Sample-Rate": str(cosyvoice.sample_rate)
                    }
                )
            else:
                model_output = cosyvoice.inference_zero_shot(
                    tts_text, 
                    prompt_text,
                    temp_wav_path,
                    stream=False
                )
        else:
            # 프롬프트 텍스트가 없으면 cross_lingual 방식
            formatted_text = tts_text
            if not formatted_text.startswith("You are a helpful assistant"):
                formatted_text = f"You are a helpful assistant.<|endofprompt|>{formatted_text}"
            
            if stream:
                def streaming_generator():
                    try:
                        model_output = cosyvoice.inference_cross_lingual(
                            formatted_text, 
                            temp_wav_path,
                            stream=True
                        )
                        yield from generate_pcm_chunks(model_output)
                    finally:
                        if temp_wav_path and os.path.exists(temp_wav_path):
                            os.remove(temp_wav_path)
                
                return StreamingResponse(
                    streaming_generator(),
                    media_type="application/octet-stream",
                    headers={
                        "X-Streaming": "true",
                        "X-Sample-Rate": str(cosyvoice.sample_rate)
                    }
                )
            else:
                model_output = cosyvoice.inference_cross_lingual(
                    formatted_text, 
                    temp_wav_path,
                    stream=False
                )
        
        if not stream:
            audio_buffer = generate_audio_bytes_non_stream(model_output)
            
            if os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)
            
            if audio_buffer:
                return StreamingResponse(
                    audio_buffer,
                    media_type="audio/wav",
                    headers={"Content-Disposition": "attachment; filename=fine_control.wav"}
                )
            raise HTTPException(status_code=500, detail="음성 생성 실패")
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        if temp_wav_path and os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/instruct")
async def inference_instruct(
    tts_text: str = Form(..., description="합성할 텍스트"),
    instruct_text: str = Form(..., description="자연어 명령"),
    prompt_wav: UploadFile = File(..., description="프롬프트 음성 파일 (WAV)"),
    stream: bool = Form(default=True, description="스트리밍 모드"),
    seed: int = Form(default=0, description="랜덤 시드 (0=랜덤, 그 외=고정)")
):
    """
    자연어 명령 모드 (스트리밍 지원)
    """
    # 시드 설정
    if seed != 0:
        set_all_random_seed(seed)
        print(f"[DEBUG] Seed set to: {seed}")
    
    # 파일 형식 검증
    if not validate_audio_file(prompt_wav.filename):
        raise HTTPException(
            status_code=400, 
            detail=f"지원하지 않는 파일 형식입니다: {prompt_wav.filename}. WAV, MP3 등 오디오 파일만 업로드하세요."
        )
    
    temp_wav_path = None
    try:
        import traceback
        
        temp_wav_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}.wav")
        with open(temp_wav_path, "wb") as f:
            content = await prompt_wav.read()
            f.write(content)
        
        # CosyVoice3 형식 (중복 방지)
        if not instruct_text.startswith("You are a helpful assistant"):
            instruct_text = f"You are a helpful assistant. {instruct_text}"
        if not instruct_text.endswith("<|endofprompt|>"):
            instruct_text = f"{instruct_text}<|endofprompt|>"
        
        if stream:
            def streaming_generator():
                try:
                    model_output = cosyvoice.inference_instruct2(
                        tts_text, 
                        instruct_text, 
                        temp_wav_path,
                        stream=True
                    )
                    yield from generate_pcm_chunks(model_output)
                finally:
                    if temp_wav_path and os.path.exists(temp_wav_path):
                        os.remove(temp_wav_path)
            
            return StreamingResponse(
                streaming_generator(),
                media_type="application/octet-stream",
                headers={
                    "X-Streaming": "true",
                    "X-Sample-Rate": str(cosyvoice.sample_rate)
                }
            )
        else:
            model_output = cosyvoice.inference_instruct2(
                tts_text, 
                instruct_text, 
                temp_wav_path,
                stream=False
            )
            
            audio_buffer = generate_audio_bytes_non_stream(model_output)
            
            if os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)
            
            if audio_buffer:
                return StreamingResponse(
                    audio_buffer,
                    media_type="audio/wav",
                    headers={"Content-Disposition": "attachment; filename=instruct.wav"}
                )
            raise HTTPException(status_code=500, detail="음성 생성 실패")
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        if temp_wav_path and os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)
        raise HTTPException(status_code=500, detail=str(e))


# 정적 파일 서빙
static_dir = os.path.join(ROOT_DIR, "demo_static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CosyVoice3 데모 서버 (스트리밍)")
    parser.add_argument('--port', type=int, default=50000, help='서버 포트')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='서버 호스트')
    parser.add_argument(
        '--model_dir',
        type=str,
        default='pretrained_models/Fun-CosyVoice3-0.5B',
        help='모델 경로'
    )
    args = parser.parse_args()
    
    print(f"🎤 CosyVoice3 모델 로딩 중: {args.model_dir}")
    cosyvoice = AutoModel(model_dir=args.model_dir)
    SAMPLE_RATE = cosyvoice.sample_rate
    print(f"✅ 모델 로딩 완료! 샘플레이트: {SAMPLE_RATE}")
    print(f"📡 스트리밍 모드 지원")
    
    os.makedirs(static_dir, exist_ok=True)
    
    print(f"🚀 서버 시작: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
