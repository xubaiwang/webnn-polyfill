import { ML } from "../mod.ts";

const ml = new ML();

const context = await ml.createContext();
const tensor = await context.createTensor({
  dataType: "float32",
  "shape": [1, 2, 3],
});
