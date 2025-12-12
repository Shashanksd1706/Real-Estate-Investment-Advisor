# streamlit_app/components.py
import streamlit as st

def input_form():
    st.subheader("Enter Property Details")

    col1, col2 = st.columns(2)

    with col1:
        State = st.text_input("State", "Karnataka")
        City = st.text_input("City", "Bangalore")
        Locality = st.text_input("Locality", "Locality_1")
        Property_Type = st.selectbox("Property Type", ["Apartment", "Independent House", "Villa", "Studio"])
        Availability_Status = st.selectbox("Availability Status", ["Ready_to_Move", "Under_Construction", "Sold"])

    with col2:
        Size_in_SqFt = st.number_input("Size in SqFt", 200, 20000, 1000)
        Price_in_Lakhs = st.number_input("Price (Lakhs)", 1.0, 10000.0, 75.0)
        BHK = st.selectbox("BHK", [1,2,3,4,5])
        Floor_No = st.number_input("Floor Number", 0, 50, 1)
        Total_Floors = st.number_input("Total Floors", 1, 60, 10)
        Year_Built = st.number_input("Year Built", 1950, 2025, 2015)
        Amenities = st.text_input("Amenities (comma separated)", "Gym,Pool")

    return {
        "State": State,
        "City": City,
        "Locality": Locality,
        "Property_Type": Property_Type,
        "Availability_Status": Availability_Status,
        "Size_in_SqFt": Size_in_SqFt,
        "Price_in_Lakhs": Price_in_Lakhs,
        "BHK": BHK,
        "Floor_No": Floor_No,
        "Total_Floors": Total_Floors,
        "Year_Built": Year_Built,
        "Amenities": Amenities
    }
