import { describe, expect, it } from "vitest";
import { codeLabel } from "./client";

describe("codeLabel", () => {
  it("formats preset and surface configs cleanly", () => {
    expect(codeLabel({ family: "bb", preset: "bb72" })).toBe("bb72");
    expect(codeLabel({ family: "surface", distance: 5 })).toBe("surface_d5");
    expect(codeLabel({ family: "hgp" })).toBe("hgp");
  });
});
