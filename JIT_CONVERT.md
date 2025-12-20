# TorchScript (JIT) 변환 가이드

이 레포에서는 학습용 `CSI_Autoencoder.forward()`가 `return_dict` 플래그에 따라 **Tensor 또는 Dict**를 반환합니다.
TorchScript의 `torch.jit.script()`는 **함수 반환 타입이 고정**되어야 해서, 아래와 같은 에러가 날 수 있습니다:

```
Previous return statement returned a value of type Dict[str, Tensor]
but this return statement returns a value of type Tensor
```

이를 피하기 위해 `convert_jit.py`는 TorchScript-friendly inference wrapper(`CSI_AutoencoderInference`)를 사용해
항상 **Tensor 출력**만 가지는 모델을 만들어 변환합니다.

## 사용법

### (권장) save_model 디렉터리에서 best/last 체크포인트 변환

```bash
python convert_jit.py --model-dir save_model/Testing1_2025-12-19_03-08-51 --tag best --method auto --validate
```

출력은 기본으로 체크포인트 옆에 생성됩니다:
- `*.torchscript.auto.pt`
- `*.torchscript.auto.pt.json` (변환 메타데이터)

### 체크포인트 경로를 직접 지정

```bash
python convert_jit.py --ckpt-path save_model/.../best_ep0001_....pt --method trace
```

## 옵션

- `--method auto|script|trace`
  - `auto`: `script()`를 먼저 시도하고 실패하면 `trace()`로 fallback
  - `trace`: 변환이 가장 잘 되는 편(대신 입력 예시 기반)
- `--validate`: 예시 입력에 대해 eager vs TorchScript 출력이 거의 같은지 검사
- `--device cpu|cuda:0`: 변환/검증을 실행할 디바이스
- `--batch-size N`: tracing/validation용 예시 입력 배치 크기

## 앞으로 에러 없이 변환하려면

- JIT로 내보낼 모델의 `forward()`는 **항상 동일한 타입**을 반환하도록 유지하는 게 가장 중요합니다.
  - 학습용/추론용 forward를 분리하거나(inference wrapper), `return_dict`처럼 반환 타입이 바뀌는 구조는 피하는 편이 안전합니다.
- `script()`가 안 되면 `trace()`가 더 잘 먹히는 경우가 많습니다(특히 Python control-flow, context manager 등).
- 변환 전 `model.eval()`/`torch.no_grad()`로 실행하세요.
