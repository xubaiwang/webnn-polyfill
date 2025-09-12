/**
 * Module internal constructor key.
 */
const INTERNAL_CONSTRUCTOR = Symbol("module internal constructor key");

export type MLPowerPreference =
  | "default"
  | "high-performance"
  | "low-power";

export interface MLContextOptions {
  powerPreference?: MLPowerPreference;
}

export class ML {
  constructor() {}

  createContext(options?: MLContextOptions): Promise<MLContext>;
  createContext(device: GPUDevice): Promise<MLContext>;
  async createContext(
    arg0?: MLContextOptions | GPUDevice,
  ): Promise<MLContext> {
    let context: MLContext;
    if (arg0 instanceof GPUDevice) {
      const device = arg0;
      context = new MLContext(
        INTERNAL_CONSTRUCTOR,
        "webgpu",
        "default",
        device,
      );
    } else {
      const options = arg0;
      const powerPreference = options?.powerPreference == "default"
        ? undefined
        : options?.powerPreference;
      const adapter = await navigator.gpu.requestAdapter({ powerPreference });
      const device = await adapter?.requestDevice();
      if (!device) throw new DOMException("NotSupportedError");
      context = new MLContext(
        INTERNAL_CONSTRUCTOR,
        "default",
        options?.powerPreference ?? "default",
        device,
      );
    }
    return context;
  }
}

export type MLNamedTensors = Record<string, MLTensor>;

export type AllowSharedBufferSource =
  | ArrayBuffer
  | SharedArrayBuffer
  | ArrayBufferView;

export class MLContext {
  // slots
  #contextType: "default" | "webgpu";
  #powerPreference: MLPowerPreference;
  #device: GPUDevice;
  #lost: Promise<MLContextLostInfo>;

  constructor(
    internal: typeof INTERNAL_CONSTRUCTOR,
    contextType: "default" | "webgpu",
    powerPreference: MLPowerPreference,
    device: GPUDevice,
  ) {
    if (internal !== INTERNAL_CONSTRUCTOR) {
      throw new TypeError("Illegal constructor");
    }
    this.#contextType = contextType;
    this.#powerPreference = powerPreference;
    this.#device = device;
    // TODO(upstream): https://github.com/denoland/deno/issues/28521
    this.#lost = device.lost?.then((device) => ({ message: device.message }));
  }

  dispatch(graph: MLGraph, inputs: MLNamedTensors, outputs: MLNamedTensors) {
    throw "unimplemented";
  }

  createTensor(descriptor: MLTensorDescriptor): Promise<MLTensor> {
    const size = descriptor.shape.reduce((a, b) => a * b) *
      datatypeByteLength(descriptor.dataType);
    let usage = GPUBufferUsage.STORAGE;
    if (descriptor.readable) usage |= GPUBufferUsage.COPY_SRC;
    if (descriptor.writable) usage |= GPUBufferUsage.COPY_DST;
    const data = this.#device.createBuffer({ size, usage });
    return Promise.resolve(
      new MLTensor(INTERNAL_CONSTRUCTOR, this, descriptor, data, false),
    );
  }

  createConstantTensor(
    descriptor: MLOperandDescriptor,
    inputData: AllowSharedBufferSource,
  ): Promise<MLTensor> {
    const size = descriptor.shape.reduce((a, b) => a * b) *
      datatypeByteLength(descriptor.dataType);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const data = this.#device.createBuffer({ size, usage });
    this.#device.queue.writeBuffer(
      data,
      0,
      // TODO: typescript buffer source incompat
      inputData as BufferSource,
    );
    return Promise.resolve(
      new MLTensor(INTERNAL_CONSTRUCTOR, this, descriptor, data, false),
    );
  }

  readTensor(tensor: MLTensor): Promise<ArrayBuffer>;
  readTensor(
    tensor: MLTensor,
    outputData: AllowSharedBufferSource,
  ): Promise<undefined>;
  readTensor(
    tensor: MLTensor,
    outputData?: AllowSharedBufferSource,
  ): Promise<ArrayBuffer | undefined> {
    throw "unimplemented";
  }

  writeTensor(tensor: MLTensor, inputData: AllowSharedBufferSource): undefined {
    throw "unimplemented";
  }

  opSupportLimits(): MLOpSupporteLimits {
    throw "unimplemented";
  }

  destroy() {
    this.#device.destroy();
  }

  get lost() {
    return this.#lost;
  }
}

export interface MLContextLostInfo {
  message: string;
}

export interface MLOpSupporteLimits {
  preferredInputLayout: MLInputOperandLayout;
  maxTensorByteLength: number;
  input: MLDataTypeLimits;
  constant: MLDataTypeLimits;
  output: MLDataTypeLimits;
}

export type MLDataTypeList = MLOperandDataType[];

export interface MLDataTypeLimits {
  dataTypes: MLDataTypeList;
}

export interface MLRankRange {
  min: number;
  max: number;
}

export interface MLTensorLimits {
  dataTypes: MLDataTypeList;
  rankRange: MLRankRange;
}

export interface MLBinarySupportLimits {
  a: MLTensorLimits;
  b: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLSingleInputSupportLimits {
  input: MLTensorLimits;
  output: MLDataTypeLimits;
}

export class MLGraph {
  constructor() {
    throw "unimplemented";
  }

  destroy() {
    throw "unimplemented";
  }
}

export type MLInputOperandLayout =
  | "nchw"
  | "nhwc";

export type MLOperandDataType =
  | "float32"
  | "float16"
  | "int32"
  | "uint32"
  | "int64"
  | "uint64"
  | "int8"
  | "uint8";

function datatypeByteLength(dt: MLOperandDataType): number {
  switch (dt) {
    case "float32":
    case "int32":
    case "uint32":
      return 4;
    case "int64":
    case "uint64":
      return 8;
    case "float16":
      return 2;
    case "int8":
    case "uint8":
      return 1;
  }
}

export interface MLOperandDescriptor {
  dataType: MLOperandDataType;
  shape: number[];
}

export class MLOperand {
  constructor() {
    throw "unimplemented";
  }
  readonly dataType: MLOperandDataType;
  readonly shape: ReadonlyArray<number>;
}

export interface MLOperatorOptions {
  label?: string;
}

export type MLNumber = bigint | number;

export interface MLTensorDescriptor extends MLOperandDescriptor {
  readable?: boolean;
  writable?: boolean;
}

export class MLTensor {
  #context: MLContext;
  #descriptor: MLTensorDescriptor;
  #pendingPromises = new Set<Promise<void>>();
  #isDestroyed: boolean = false;
  #data: GPUBuffer;
  #isConstant: boolean;
  constructor(
    internal: typeof INTERNAL_CONSTRUCTOR,
    context: MLContext,
    descriptor: MLTensorDescriptor,
    data: GPUBuffer,
    isConstant: boolean,
  ) {
    if (internal != INTERNAL_CONSTRUCTOR) {
      throw new TypeError("Illegal constructor");
    }
    this.#context = context;
    this.#descriptor = { ...descriptor };
    this.#data = data;
    this.#isConstant = isConstant;
  }

  get dataType(): MLOperandDataType {
    return this.#descriptor.dataType;
  }

  get shape(): ReadonlyArray<number> {
    return this.#descriptor.shape;
  }

  get readable(): boolean {
    return this.#descriptor.readable ?? false;
  }

  get writable(): boolean {
    return this.#descriptor.writable ?? false;
  }

  get constant(): boolean {
    return this.#isConstant;
  }

  destroy() {
    this.#isDestroyed = true;
    this.#data.destroy();
  }
}

export type MLNamedOperands = Record<string, MLOperand>;

export class MLGraphBuilder {
  constructor(context: MLContext) {
    throw "unimplemented";
  }

  input(name: string, descriptor: MLOperandDescriptor): MLOperand {
    throw "unimplemented";
  }

  constant(
    descriptor: MLOperandDescriptor,
    buffer: AllowSharedBufferSource,
  ): MLOperand;
  constant(type: MLOperandDataType, value: MLNumber): MLOperand;
  constant(tensor: MLTensor): MLOperand;
  constant(
    arg0: MLOperandDescriptor | MLOperandDataType | MLTensor,
    arg1?: AllowSharedBufferSource | MLNumber,
  ): MLOperand {
    throw "unimplemented";
  }

  build(outputs: MLNamedOperands): Promise<MLGraph> {
    throw "unimplemented";
  }

  argMin(
    input: MLOperand,
    axis: number,
    options?: MLArgMinMaxOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  argMax(
    input: MLOperand,
    axis: number,
    options?: MLArgMinMaxOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  batchNormalization(
    input: MLOperand,
    mean: MLOperand,
    variance: MLOperand,
    options?: MLBatchNormalizationOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  cast(
    input: MLOperand,
    type: MLOperandDataType,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  clamp(input: MLOperand, options?: MLClampOptions): MLOperand {
    throw "unimplemented";
  }

  concat(
    inputs: MLOperand[],
    axis: number,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  conv2d(
    input: MLOperand,
    filter: MLOperand,
    options?: MLConv2dOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  convTranspose2d(
    input: MLOperand,
    filter: MLOperand,
    options?: MLConvTranspose2dFilterOperandLayout,
  ): MLOperand {
    throw "unimplemented";
  }

  cumulativeSum(
    input: MLOperand,
    axis: number,
    options?: MLCumulativeSumOptions,
  ): MLOperand {
    throw "unimplmented";
  }

  add(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  sub(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  mul(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  div(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  max(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  min(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  pow(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  equal(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  notEqual(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  greater(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  greaterOrEqual(
    a: MLOperand,
    b: MLOperand,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  lesser(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  lesserOrEqual(
    a: MLOperand,
    b: MLOperand,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  logicalNot(a: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  logicalAnd(
    a: MLOperand,
    b: MLOperand,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  logicalOr(
    a: MLOperand,
    b: MLOperand,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  logicalXor(
    a: MLOperand,
    b: MLOperand,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  isNaN(a: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  isInfinite(a: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  abs(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  ceil(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  cos(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  erf(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  exp(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  floor(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  identity(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  log(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  neg(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  reciprocal(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  roundEven(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  sin(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  sign(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  sqrt(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  tan(input: MLOperand, options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  dequantizeLinear(
    input: MLOperand,
    scale: MLOperand,
    zeroPoint: MLOperand,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  quantizeLinear(
    input: MLOperand,
    scale: MLOperand,
    zeroPoint: MLOperand,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  elu(input: MLOperand, options?: MLEluOptions): MLOperand {
    throw "unimplemented";
  }

  expand(
    input: MLOperand,
    newShape: number[],
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  gather(
    input: MLOperand,
    indices: MLOperand,
    options?: MLGatherOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  gatherElements(
    input: MLOperand,
    indices: MLOperand,
    options?: MLGatherOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  gatherND(
    input: MLOperand,
    indices: MLOperand,
    options?: MLGatherOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  gelu(input: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  gemm(a: MLOperand, b: MLOperand, options?: MLGemmOptions): MLOperand {
    throw "unimplemented";
  }

  gru(
    input: MLOperand,
    weight: MLOperand,
    recurrentWeight: MLOperand,
    steps: number[],
    hiddenSize: number[],
    options?: MLGruOptions,
  ): MLOperand[] {
    throw "unimplemented";
  }

  gruCell(
    input: MLOperand,
    weight: MLOperand,
    recurrentWeight: MLOperand,
    hiddenState: MLOperand,
    hiddenSize: number,
    options?: MLGruOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  hardSigmoid(inptut: MLOperand, options?: MLHardSigmoidOptions): MLOperand {
    throw "unimplemented";
  }

  hardSwish(inptut: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  instanceNormalization(
    input: MLOperand,
    options?: MLInstanceNormalizationOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  layerNormalization(
    input: MLOperand,
    options?: MLLayerNormalizationOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  leakyRelu(
    input: MLOperand,
    options?: MLLeakyReluOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  linear(
    input: MLOperand,
    options?: MLLinearOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  lstm(
    input: MLOperand,
    weight: MLOperand,
    recurrentWeight: MLOperand,
    steps: number,
    hiddenSize: number,
    options?: MLLstmOptions,
  ): MLOperand[] {
    throw "unimplemented";
  }

  lstmCell(
    input: MLOperand,
    weight: MLOperand,
    recurrentWeight: MLOperand,
    hiddenState: MLOperand,
    cellState: MLOperand,
    hiddenSize: number,
    options?: MLLstmCellOptions,
  ): MLOperand[] {
    throw "unimplemented";
  }

  matmul(a: MLOperand, b: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  pad(
    input: MLOperand,
    beginningPadding: number,
    endingPadding: number,
    options?: MLPadOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  averagePool2d(input: MLOperand, options?: MLPool2dOptions): MLOperand {
    throw "unimplemented";
  }

  l2Pool2d(input: MLOperand, options?: MLPool2dOptions): MLOperand {
    throw "unimplemented";
  }

  maxPool2d(input: MLOperand, options?: MLPool2dOptions): MLOperand {
    throw "unimplemented";
  }

  prelu(
    input: MLOperand,
    slope: MLOperand,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  reduceL1(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  reduceL2(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  reduceLogSum(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  reduceLogSumExp(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  reduceMax(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  reduceMean(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  reduceMin(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  reduceProduct(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  reduceSum(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  reduceSumSquare(input: MLOperand, options?: MLReduceOptions): MLOperand {
    throw "unimplemented";
  }

  relu(input: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  resample2d(
    input: MLOperand,
    newShape: number[],
    options?: MLOperatorOptions,
  ) {
    throw "unimplemented";
  }

  reshape(input: MLOperand, newShape: number[], options?: MLOperatorOptions) {
    throw "unimplemented";
  }

  reverse(input: MLOperand, options?: MLReverseOptions) {
    throw "unimplemented";
  }

  scatterElements(
    input: MLOperand,
    indices: MLOperand,
    updates: MLOperand,
    options?: MLScatterOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  scatterND(
    input: MLOperand,
    indices: MLOperand,
    updates: MLOperand,
    options?: MLScatterOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  sigmoid(input: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  slice(
    input: MLOperand,
    starts: number[],
    sizes: number[],
    options?: MLSliceOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  softmax(
    input: MLOperand,
    axis: number,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  softplus(
    input: MLOperand,
    axis: number,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  softsign(
    input: MLOperand,
    axis: number,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  split(
    input: MLOperand,
    splits: number | number[],
    options?: MLSplitOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  tanh(input: MLOperand, options?: MLOperatorOptions): MLOperand {
    throw "unimplemented";
  }

  tile(
    input: MLOperand,
    repetitions: number[],
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }

  transpose(input: MLOperand, options?: MLTransposeOptions): MLOperand {
    throw "unimplemented";
  }

  triangular(input: MLOperand, options?: MLTriangularOptions): MLOperand {
    throw "unimplemented";
  }

  where(
    confition: MLOperand,
    trueValue: MLOperand,
    falseValue: MLOperand,
    options?: MLOperatorOptions,
  ): MLOperand {
    throw "unimplemented";
  }
}

export interface MLArgMinMaxOptions extends MLOperatorOptions {
  keepDimensions?: boolean;
  outputDataTypes?: MLOperandDataType;
}

export interface MLOpSupportLimits {
  argMin: MLSingleInputSupportLimits;
  argMax: MLSingleInputSupportLimits;
}

export interface MLBatchNormalizationOptions extends MLOperatorOptions {
  scale: MLOperand;
  bias: MLOperand;
  axis?: number;
  epsilon?: number;
}

export interface MLOpSupportLimits {
  batchNormalization: MLBatchNormalizationOptions;
}

export interface MLOpSupportLimits {
  cast: MLSingleInputSupportLimits;
}

export interface MLClampOptions extends MLOperatorOptions {
  minValue: MLNumber;
  maxValue: MLNumber;
}

export interface MLOpSupportLimits {
  clamp: MLSingleInputSupportLimits;
}

export interface MLConcatSupportLimits {
  inputs: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  concat: MLConcatSupportLimits;
}

export type MLConv2dFilterOperandLayout =
  | "oihw"
  | "hwio"
  | "ohwi"
  | "ihwo";

export interface MLConv2dOptions extends MLOperatorOptions {
  padding: number[];
  strides: number[];
  dilations: number[];
  group?: number;
  inputLayout?: MLInputOperandLayout;
  filterLayout?: MLConv2dFilterOperandLayout;
  bias: MLOperand;
}

export interface MLConv2dSupportLimits {
  input: MLTensorLimits;
  filter: MLTensorLimits;
  bias: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  conv2d: MLConv2dSupportLimits;
}

export type MLConvTranspose2dFilterOperandLayout =
  | "iohw"
  | "hwoi"
  | "ohwi";

export interface MLConvTranspose2dOptions extends MLOperatorOptions {
  padding: number[];
  strides: number[];
  dilations: number[];
  outputPadding: number[];
  outputSizes: number[];
  group?: number;
  inputLayout?: MLInputOperandLayout;
  filterLayout?: MLConvTranspose2dFilterOperandLayout;
  bias: MLOperand;
}

export interface MLOpSupportLimits {
  convTranspose2d: MLConv2dSupportLimits;
}

export interface MLCumulativeSumOptions extends MLOperatorOptions {
  exclusive?: boolean;
  reversed?: boolean;
}

export interface MLOpSupportLimits {
  cumulativeSum: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  add: MLBinarySupportLimits;
  sub: MLBinarySupportLimits;
  mul: MLBinarySupportLimits;
  div: MLBinarySupportLimits;
  max: MLBinarySupportLimits;
  min: MLBinarySupportLimits;
  pow: MLBinarySupportLimits;
}

export interface MLLogicalNotSupportLimits {
  a: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  equal: MLBinarySupportLimits;
  notEqual: MLBinarySupportLimits;
  greater: MLBinarySupportLimits;
  greaterOrEqual: MLBinarySupportLimits;
  lesser: MLBinarySupportLimits;
  lessOrEqual: MLBinarySupportLimits;
  logicalNot: MLLogicalNotSupportLimits;
  logicalAnd: MLBinarySupportLimits;
  logicalOr: MLBinarySupportLimits;
  logicalXor: MLBinarySupportLimits;
  isNaN: MLLogicalNotSupportLimits;
  isInfinite: MLLogicalNotSupportLimits;
}

export interface MLOpSupportLimits {
  abs: MLSingleInputSupportLimits;
  ceil: MLSingleInputSupportLimits;
  cos: MLSingleInputSupportLimits;
  erf: MLSingleInputSupportLimits;
  exp: MLSingleInputSupportLimits;
  floor: MLSingleInputSupportLimits;
  identity: MLSingleInputSupportLimits;
  log: MLSingleInputSupportLimits;
  neg: MLSingleInputSupportLimits;
  reciprocal: MLSingleInputSupportLimits;
  roundEven: MLSingleInputSupportLimits;
  sin: MLSingleInputSupportLimits;
  sign: MLSingleInputSupportLimits;
  sqrt: MLSingleInputSupportLimits;
  tan: MLSingleInputSupportLimits;
}

export interface MLQuantizeDequantizeLinearSupportLimit {
  input: MLTensorLimits;
  scale: MLTensorLimits;
  zeroPoint: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  dequantizeLinear: MLQuantizeDequantizeLinearSupportLimit;
}

export interface MLOpSupportLimits {
  quantizeLinear: MLQuantizeDequantizeLinearSupportLimit;
}

export interface MLEluOptions extends MLOperatorOptions {
  alpha?: number;
}

export interface MLOpSupportLimits {
  elu: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  expand: MLSingleInputSupportLimits;
}

export interface MLGatherOptions extends MLOperatorOptions {
  axis?: number;
}

export interface MLGatherSupportLimits {
  input: MLTensorLimits;
  indices: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  gather: MLGatherSupportLimits;
}

export interface MLOpSupportLimits {
  gatherElement: MLGatherSupportLimits;
}

export interface MLOpSupportLimits {
  gatherND: MLGatherSupportLimits;
}

export interface MLOpSupportLimits {
  gelu: MLSingleInputSupportLimits;
}

export interface MLGemmOptions extends MLOperatorOptions {
  c: MLOperand;
  alpha?: number;
  beta?: number;
  aTranspose?: boolean;
  bTranspose?: boolean;
}

export interface MLGemmSupportLimits {
  a: MLTensorLimits;
  b: MLTensorLimits;
  c: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  gemm: MLGemmSupportLimits;
}

export type MLGruWeightLayout =
  | "zrn"
  | "rzn";

export type MLRecurrentNetworkActivation =
  | "relu"
  | "sigmoid"
  | "tanh";

export type MLRecurrentNetworkDirection =
  | "forward"
  | "backward"
  | "both";

export interface MLGruOptions extends MLOperatorOptions {
  bias: MLOperand;
  recurrentBias: MLOperand;
  initialHiddenState: MLOperand;
  resetAfter?: boolean;
  returnSequence?: boolean;
  direction?: MLRecurrentNetworkDirection;
  latout?: MLGruWeightLayout;
  activations?: MLRecurrentNetworkActivation[];
}

export interface MLGruSupportLimits {
  input: MLTensorLimits;
  weight: MLTensorLimits;
  recurrentWEight: MLTensorLimits;
  bias: MLTensorLimits;
  recurrentBias: MLTensorLimits;
  initialHiddenState: MLTensorLimits;
  outputs: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  gru: MLGruSupportLimits;
}

export interface MLGruCellOptions extends MLOperatorOptions {
  bias: MLOperand;
  recurrentBias: MLOperand;
  resetAfter?: boolean;
  layout?: MLGruWeightLayout;
  activations?: MLRecurrentNetworkActivation[];
}

export interface MLGruCellSupportLimits {
  input: MLTensorLimits;
  weight: MLTensorLimits;
  recurrentWEight: MLTensorLimits;
  hiddenState: MLTensorLimits;
  bias: MLTensorLimits;
  recurrentBias: MLTensorLimits;
  outputs: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  gruCell: MLGruCellSupportLimits;
}

export interface MLHardSigmoidOptions extends MLOperatorOptions {
  alpha?: number;
  beta?: number;
}

export interface MLOpSupportLimits {
  hardSigmoid: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  hardSwish: MLSingleInputSupportLimits;
}

export interface MLInstanceNormalizationOptions extends MLOperatorOptions {
  scale: MLOperand;
  bias: MLOperand;
  epsilon?: number;
  layout?: MLInputOperandLayout;
}

export interface MLNormalizationSupportLimits {
  input: MLTensorLimits;
  scale: MLTensorLimits;
  bias: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  instanceNormalization: MLNormalizationSupportLimits;
}

export interface MLLayerNormalizationOptions extends MLOperatorOptions {
  scale: MLOperand;
  bias: MLOperand;
  axes: number[];
  epsilon?: number;
}

export interface MLOpSupportLimits {
  layerNormalization: MLNormalizationSupportLimits;
}

export interface MLLeakyReluOptions extends MLOperatorOptions {
  alpha?: number;
}

export interface MLOpSupportLimits {
  leakyRelu: MLSingleInputSupportLimits;
}

export interface MLLinearOptions extends MLOperatorOptions {
  alpha?: number;
  beta?: number;
}

export interface MLOpSupportLimits {
  linear: MLSingleInputSupportLimits;
}

export type MLLstmWeightLayout =
  | "iofg"
  | "ifgo";

export interface MLLstmOptions extends MLOperatorOptions {
  bias: MLOperand;
  recurrentBias: MLOperand;
  peepholeWeight: MLOperand;
  initialHiddenState: MLOperand;
  initialCellState: MLOperand;
  returnSequence?: boolean;
  direction?: MLRecurrentNetworkDirection;
  layout?: MLLstmWeightLayout;
  activations?: MLRecurrentNetworkActivation[];
}

export interface MLLstmSupportLimits {
  input: MLTensorLimits;
  weight: MLTensorLimits;
  recurrentWeight: MLTensorLimits;
  bias: MLTensorLimits;
  peepholeWeight: MLTensorLimits;
  initialHiddenState: MLTensorLimits;
  initialCellState: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  lstm: MLSingleInputSupportLimits;
}

export interface MLLstmCellOptions extends MLOperatorOptions {
  bias: MLOperand;
  recurrentBias: MLOperand;
  peepholeWeight: MLOperand;
  layout?: MLLstmWeightLayout;
  activations?: MLRecurrentNetworkActivation[];
}

export interface MLLstmCellSupportLimits {
  input: MLTensorLimits;
  weight: MLTensorLimits;
  recurrentWeight: MLTensorLimits;
  hiddenState: MLTensorLimits;
  cellState: MLTensorLimits;
  bias: MLTensorLimits;
  recurrentBase: MLTensorLimits;
  peepholeWeight: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  lstmCell: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  matmul: MLBinarySupportLimits;
}

export type MLPaddingMode =
  | "constant"
  | "edge"
  | "reflection";

export interface MLPadOptions extends MLOperatorOptions {
  mode?: MLPaddingMode;
  value?: MLNumber;
}

export interface MLOpSupportLimits {
  pad: MLSingleInputSupportLimits;
}

export type MLRoundingType =
  | "floor"
  | "ceil";

export interface MLPool2dOptions extends MLOperatorOptions {
  windowDimentsions: number[];
  padding: number[];
  strides: number[];
  dilations: number[];
  layout?: MLInputOperandLayout;
  roundingType?: MLRoundingType;
  outputSizes: number[];
}

export interface MLOpSupportLimits {
  averagePool2d: MLSingleInputSupportLimits;
  l2Pool2d: MLSingleInputSupportLimits;
  maxPool2d: MLSingleInputSupportLimits;
}

export interface MLPreluSupportLimits {
  input: MLTensorLimits;
  slope: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  prelu: MLPreluSupportLimits;
}

export interface MLReduceOptions extends MLOperatorOptions {
  axes: number[];
  keepDimensions?: boolean;
}

export interface MLOpSupportLimits {
  reduceL1: MLSingleInputSupportLimits;
  reduceL2: MLSingleInputSupportLimits;
  reduceLogSum: MLSingleInputSupportLimits;
  reduceLogSumExp: MLSingleInputSupportLimits;
  reduceMax: MLSingleInputSupportLimits;
  reduceMean: MLSingleInputSupportLimits;
  reduceMin: MLSingleInputSupportLimits;
  reduceProduct: MLSingleInputSupportLimits;
  reduceSum: MLSingleInputSupportLimits;
  reduceSumSquare: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  relu: MLSingleInputSupportLimits;
}

export type MLInterpolationMode =
  | "nearest-neighbor"
  | "linear";

export interface MLResample2dOptions extends MLOperatorOptions {
  mode?: MLInterpolationMode;
  scales: number[];
  sizes: number[];
  axes: number[];
}

export interface MLOpSupportLimits {
  resample2d: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  reshape: MLSingleInputSupportLimits;
}

export interface MLReverseOptions extends MLOperatorOptions {
  axes: number[];
}

export interface MLOpSupportLimits {
  reverse: MLSingleInputSupportLimits;
}

export interface MLScatterOptions extends MLOperatorOptions {
  axis?: number;
}

export interface MLScatterSupportLimits {
  input: MLTensorLimits;
  indices: MLTensorLimits;
  updates: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  scatterElements: MLScatterSupportLimits;
}

export interface MLOpSupportLimits {
  scatterND: MLScatterSupportLimits;
}

export interface MLOpSupportLimits {
  sigmoid: MLSingleInputSupportLimits;
}

export interface MLSliceOptions extends MLOperatorOptions {
  strides: number[];
}

export interface MLOpSupportLimits {
  slice: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  softmax: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  softplus: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  softsign: MLSingleInputSupportLimits;
}

export interface MLSplitOptions extends MLOperatorOptions {
  axis?: number;
}

export interface MLSplitSupportLimits {
  input: MLTensorLimits;
  outputs: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  split: MLSplitSupportLimits;
}

export interface MLOpSupportLimits {
  tanh: MLSingleInputSupportLimits;
}

export interface MLOpSupportLimits {
  tile: MLSingleInputSupportLimits;
}

export interface MLTransposeOptions extends MLOperatorOptions {
  permutation: number[];
}

export interface MLOpSupportLimits {
  transpose: MLSingleInputSupportLimits;
}

export interface MLTriangularOptions extends MLOperatorOptions {
  upper?: boolean;
  diagonal?: number;
}

export interface MLOpSupportLimits {
  triangular: MLSingleInputSupportLimits;
}

export interface MLWhereSupportLimits {
  condition: MLTensorLimits;
  trueValue: MLTensorLimits;
  falseValue: MLTensorLimits;
  output: MLDataTypeLimits;
}

export interface MLOpSupportLimits {
  where: MLWhereSupportLimits;
}
