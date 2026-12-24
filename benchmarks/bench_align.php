<?php
declare(strict_types=1);

/**
 * Parity check for the BGE-small benchmark: compare core PHP WordPiece ids and
 * CLS embedding against the text extension Rust tokenizer + Encoder output.
 *
 * Usage:
 *   php -d extension=onnxruntime.so -d extension=ort_text.so bench_align.php spec.json
 */

require __DIR__ . '/php_wordpiece.php';

if ($argc !== 2) {
    fwrite(STDERR, 'usage: bench_align.php <spec.json>' . "\n");
    exit(2);
}

$spec = json_decode(file_get_contents($argv[1]), true, 512, JSON_THROW_ON_ERROR);
$model = (string) $spec['model'];
$tokenizerPath = (string) $spec['tokenizer'];
$text = (string) ($spec['text'] ?? 'The quick brown fox jumps over the lazy dog.');
$sequenceLength = (int) ($spec['sequence_length'] ?? 64);

$wp = new BenchWordPieceTokenizer($tokenizerPath);
$coreEncoded = $wp->encodeBatch($text, 1, $sequenceLength);

$coreSession = new OnnxRuntime\Session($model, new OnnxRuntime\SessionOptions());
$coreInputs = [];
foreach ($coreEncoded as $name => $values) {
    $coreInputs[$name] = OnnxRuntime\Tensor::fromArray($values, 'int64');
}
$coreOut = $coreSession->run($coreInputs);
$coreTensor = $coreOut['last_hidden_state'] ?? null;
if ($coreTensor === null) {
    fwrite(STDERR, 'core outputs: ' . implode(',', array_keys($coreOut)) . "\n");
    throw new RuntimeException('last_hidden_state missing');
}
$coreArr = $coreTensor->toArray();
$coreCls = $coreArr[0][0];
$coreDim = count($coreCls);

$tok = new OnnxRuntime\Text\Tokenizer();
$tok->load(['tokenizer' => $tokenizerPath]);
$textIds = $tok->encode($text, ['addSpecialTokens' => true])['ids'];

$encoder = new OnnxRuntime\Text\Encoder();
$encoder->load([
    'model' => $model,
    'session' => $coreSession,
    'tokenizer' => $tok,
    'maxBatchSize' => 1,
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
$textResult = $encoder->encode([$text]);
$textVec = $textResult['vectors'][0] ?? null;
if (!is_array($textVec)) {
    fwrite(STDERR, 'text result: ' . json_encode($textResult) . "\n");
    throw new RuntimeException('text vector missing');
}

$coreIds = $coreEncoded['input_ids'][0];
$padLength = count($coreIds) - count($textIds);
$unpaddedCore = array_slice($coreIds, 0, count($textIds));
$idsMatch = ($unpaddedCore === $textIds);

$dot = 0.0;
$normA = 0.0;
$normB = 0.0;
$textDim = count($textVec);
$n = min($coreDim, $textDim);
for ($i = 0; $i < $n; $i++) {
    $a = (float) $coreCls[$i];
    $b = (float) $textVec[$i];
    $dot += $a * $b;
    $normA += $a * $a;
    $normB += $b * $b;
}
$cosine = $dot / (sqrt($normA) * sqrt($normB));

echo json_encode([
    'core_ids_len' => count($coreIds),
    'text_ids_len' => count($textIds),
    'core_padded_ids' => $padLength,
    'ids_match' => $idsMatch,
    'core_dim' => $coreDim,
    'text_dim' => $textDim,
    'embedding_cosine' => $cosine,
], JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES), "\n";
