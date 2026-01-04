import { http } from "@/utils/http";
import { baseUrlApi } from "@/api/utils";

export const getPatientList = (data?: object) => {
  return http.request<any>("get", baseUrlApi("getPatientList"));
};
