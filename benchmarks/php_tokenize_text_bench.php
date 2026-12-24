<?php
declare(strict_types=1);

/**
 * Core (PHP WordPiece + core Session) vs text extension (Rust Tokenizer +
 * Encoder) end-to-end comparison on the same BGE-small model.
 *
 * Columns:
 *   php_tokenize       : core BenchWordPiece tokenizer only, no tensor/run
 *   php_tokenize_ort   : PHP tokenizer + tensor build + ORT run (core e2e)
 *   php_ort            : ORT run only, pre-built int64 inputs (forward baseline)
 *   text_tokenize      : Text\Tokenizer encode only, no forward
 *   text_e2e           : Text\Encoder encode (tokenize + forward + pooling, e2e)
 *
 * Session/encoder construction is excluded from every measured section. The
 * ort_text extension is optional: its columns are skipped when not loaded.
 *
 * Usage:
 *   php -n -d extension=modules/onnxruntime.so \
 *       -d extension=modules/ort_text.so \
 *     benchmarks/php_tokenize_text_bench.php spec.json
 *
 * spec.json keys: model, tokenizer, text, batch_size, sequence_length,
 * iterations, warmup, rounds, threads, provider (cpu|openvino),
 * openvino_lib, openvino_device.
 */

require __DIR__ . '/php_wordpiece.php';

if ($argc !== 2) {
    fwrite(STDERR, "usage: php_tokenize_text_bench.php <spec.json>\n");
    exit(2);
}

$spec = json_decode(file_get_contents($argv[1]), true, 512, JSON_THROW_ON_ERROR);

$model = (string) $spec['model'];
$tokenizerPath = (string) $spec['tokenizer'];
$text = (string) ($spec['text'] ?? 'The quick brown fox jumps over the lazy dog.');
$batchSize = (int) ($spec['batch_size'] ?? 8);
$sequenceLength = (int) ($spec['sequence_length'] ?? 64);
$iterations = (int) ($spec['iterations'] ?? 100);
$warmup = (int) ($spec['warmup'] ?? 3);
$rounds = (int) ($spec['rounds'] ?? 3);
$threads = (int) ($spec['threads'] ?? 1);
$provider = (string) ($spec['provider'] ?? 'cpu');
$openvinoLib = $spec['openvino_lib'] ?? null;
$openvinoDevice = $spec['openvino_device'] ?? null;

$hasText = extension_loaded('ort_text');
if (!is_file($model)) {
    throw new RuntimeException('model not found: ' . $model);
}
if (!is_file($tokenizerPath)) {
    throw new RuntimeException('tokenizer.json not found: ' . $tokenizerPath);
}

function summarize(array $times): array
{
    sort($times);
    $n = count($times);
    if ($n === 0) {
        return ['mean_ms' => null, 'p50_ms' => null, 'p95_ms' => null, 'min_ms' => null, 'max_ms' => null];
    }
    return [
        'mean_ms' => array_sum($times) / $n,
        'p50_ms' => $times[(int) floor($n * 0.50)],
        'p95_ms' => $times[min($n - 1, (int) floor($n * 0.95))],
        'min_ms' => $times[0],
        'max_ms' => $times[$n - 1],
    ];
}

function makeOptions(string $provider, ?string $openvinoLib, ?string $openvinoDevice, int $threads): OnnxRuntime\SessionOptions
{
    $options = new OnnxRuntime\SessionOptions();
    $options->setIntraOpNumThreads($threads);

    if ($provider === 'cpu') {
        return $options;
    }

    if ($provider === 'openvino') {
        static $registeredEp = false;
        if (!is_string($openvinoLib) || !is_file($openvinoLib)) {
            throw new RuntimeException('OpenVINO plugin not found: ' . (string) $openvinoLib);
        }
        $runtime = OnnxRuntime\Runtime::default();
        if (!$registeredEp) {
            $runtime->registerExecutionProviderLibrary('openvino', $openvinoLib);
            $registeredEp = true;
        }
        $selected = null;
        $wanted = $openvinoDevice ?? 'OpenVINOExecutionProvider';
        foreach ($runtime->getEpDevices() as $device) {
            if ($device->epName() === $wanted) {
                $selected = $device;
                break;
            }
        }
        if ($selected === null) {
            throw new RuntimeException('OpenVINO device not found: ' . $wanted);
        }
        $options->appendEpDevice($selected);
        return $options;
    }

    throw new RuntimeException('unknown provider: ' . $provider);
}

$runOnce = static function (callable $fn, int $warmup, int $iterations): array {
    for ($i = 0; $i < $warmup; $i++) {
        $fn();
    }
    $times = [];
    for ($i = 0; $i < $iterations; $i++) {
        $start = hrtime(true);
        $fn();
        $times[] = (hrtime(true) - $start) / 1e6;
    }
    return summarize($times);
};

// Repeat each column across several rounds and report the best case (minimum
// p50/min/p95 across rounds), so an unrelated background process does not
// inflate the headline numbers. mean is averaged over rounds, max is the
// worst observed.
$runBest = static function (callable $fn, int $warmup, int $iterations, int $rounds) use ($runOnce): array {
    $perRound = [];
    for ($r = 0; $r < $rounds; $r++) {
        $perRound[] = $runOnce($fn, $warmup, $iterations);
    }
    $pick = static fn(string $key, string $reduce): ?float => array_reduce(
        $perRound,
        fn($acc, $s) => $acc === null ? $s[$key] : ($reduce === 'min' ? min($acc, $s[$key]) : max($acc, $s[$key])),
        null,
    );
    $means = array_column($perRound, 'mean_ms');
    return [
        'mean_ms' => array_sum($means) / count($means),
        'p50_ms' => $pick('p50_ms', 'min'),
        'p95_ms' => $pick('p95_ms', 'min'),
        'min_ms' => $pick('min_ms', 'min'),
        'max_ms' => $pick('max_ms', 'max'),
        'rounds' => $rounds,
    ];
};

// ---- core path -------------------------------------------------------------
$wp = new BenchWordPieceTokenizer($tokenizerPath);

$coreSession = new OnnxRuntime\Session($model, makeOptions($provider, $openvinoLib, $openvinoDevice, $threads));

$coreEncoded = $wp->encodeBatch($text, $batchSize, $sequenceLength);
$coreInputs = [];
foreach ($coreEncoded as $name => $values) {
    $coreInputs[$name] = OnnxRuntime\Tensor::fromArray($values, 'int64');
}

$columns = [];

$columns['php_tokenize'] = $runBest(
    static fn() => $wp->encodeBatch($text, $batchSize, $sequenceLength),
    $warmup,
    $iterations,
    $rounds,
);

$columns['php_tokenize_ort'] = $runBest(
    static function () use ($wp, $coreSession, $text, $batchSize, $sequenceLength): void {
        $encoded = $wp->encodeBatch($text, $batchSize, $sequenceLength);
        $inputs = [];
        foreach ($encoded as $name => $values) {
            $inputs[$name] = OnnxRuntime\Tensor::fromArray($values, 'int64');
        }
        $coreSession->run($inputs);
    },
    $warmup,
    $iterations,
    $rounds,
);

$columns['php_ort'] = $runBest(
    static fn() => $coreSession->run($coreInputs),
    $warmup,
    $iterations,
    $rounds,
);

// ---- text path -------------------------------------------------------------
$tokenLength = null;
if ($hasText) {
    $textSession = new OnnxRuntime\Session($model, makeOptions($provider, $openvinoLib, $openvinoDevice, $threads));

    $tok = new OnnxRuntime\Text\Tokenizer();
    $tok->load(['tokenizer' => $tokenizerPath]);
    $tokenLength = count($tok->encode($text, ['addSpecialTokens' => true])['ids']);

    $encoder = new OnnxRuntime\Text\Encoder();
    $encoder->load([
        'model' => $model,
        'session' => $textSession,
        'tokenizer' => $tok,
        'maxBatchSize' => $batchSize,
        'inputs' => [
            'inputIds' => 'input_ids',
            'attentionMask' => 'attention_mask',
            'typeIds' => 'token_type_ids',
            'typeIdsMode' => 'auto',
        ],
        'outputs' => ['tokenEmbeddings' => 'last_hidden_state'],
        'pooling' => 'cls',
        'padding' => ['tokenId' => 0],
    ]);

    $textBatch = array_fill(0, $batchSize, $text);

    $columns['text_tokenize'] = $runBest(
        static function () use ($tok, $text, $batchSize): void {
            for ($i = 0; $i < $batchSize; $i++) {
                $tok->encode($text, ['addSpecialTokens' => true]);
            }
        },
        $warmup,
        $iterations,
        $rounds,
    );

    $columns['text_e2e'] = $runBest(
        static fn() => $encoder->encode($textBatch),
        $warmup,
        $iterations,
        $rounds,
    );
}

$result = [
    'platform' => PHP_OS,
    'machine' => php_uname('m'),
    'provider' => $provider,
    'php_version' => PHP_VERSION,
    'core_extension_version' => phpversion('onnxruntime') ?: null,
    'text_extension_version' => $hasText ? (phpversion('ort_text') ?: null) : null,
    'onnxruntime_version' => OnnxRuntime\Runtime::default()->getVersion(),
    'model' => basename($model),
    'tokenizer' => basename($tokenizerPath),
    'text' => $text,
    'batch_size' => $batchSize,
    'sequence_length' => $sequenceLength,
    'token_length' => $tokenLength,
    'iterations' => $iterations,
    'rounds' => $rounds,
    'warmup' => $warmup,
    'threads' => $threads,
    'columns' => $columns,
];

echo json_encode($result, JSON_THROW_ON_ERROR | JSON_PRETTY_PRINT), "\n";
