import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(page_title="Sales Forecasting Dashboard",layout="wide")

@st.cache_data
def load_data():
    df=pd.read_csv("train.csv")
    df["Order Date"]=pd.to_datetime(df["Order Date"],format="%d/%m/%Y")
    df["Ship Date"]=pd.to_datetime(df["Ship Date"],format="%d/%m/%Y")
    df["Year"]=df["Order Date"].dt.year
    return df

df=load_data()
page=st.sidebar.radio("Navigation",["Sales Overview","Forecast Explorer","Anomaly Report","Product Demand Segments"])

if page=="Sales Overview":
    st.title("Sales Overview")
    a,b,c,d=st.columns(4)
    a.metric("Total Sales",f"${df['Sales'].sum():,.0f}")
    b.metric("Orders",df["Order ID"].nunique())
    c.metric("Categories",df["Category"].nunique())
    d.metric("Regions",df["Region"].nunique())
    yearly=df.groupby("Year",as_index=False)["Sales"].sum()
    monthly=df.groupby(pd.Grouper(key="Order Date",freq="ME"))["Sales"].sum().reset_index()
    st.plotly_chart(px.bar(yearly,x="Year",y="Sales"),use_container_width=True)
    st.plotly_chart(px.line(monthly,x="Order Date",y="Sales"),use_container_width=True)

elif page == "Forecast Explorer":

    st.title("📈 Forecast Explorer")

    forecast = pd.read_csv(r"C:\Users\Shantanu\Desktop\Task 1 - Copy\forecast_results.csv")

    st.subheader("Forecast Results")

    st.dataframe(forecast)

    fig = px.line(
        forecast,
        x="Month",
        y=["SARIMA","Prophet","XGBoost"],
        markers=True,
        title="Forecast Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    selected_model = st.selectbox(
        "Choose Forecast Model",
        ["SARIMA","Prophet","XGBoost"]
    )

    st.subheader(f"{selected_model} Forecast")

    st.line_chart(
        forecast.set_index("Month")[selected_model]
    )

    st.download_button(
        "Download Forecast",
        forecast.to_csv(index=False),
        "forecast_results.csv",
        "text/csv"
    )

elif page=="Anomaly Report":
    weekly=df.groupby(pd.Grouper(key="Order Date",freq="W"))["Sales"].sum().reset_index()
    iso=IsolationForest(contamination=0.03,random_state=42)
    weekly["Anomaly"]=iso.fit_predict(weekly[["Sales"]])
    fig=px.line(weekly,x="Order Date",y="Sales")
    an=weekly[weekly["Anomaly"]==-1]
    fig.add_scatter(x=an["Order Date"],y=an["Sales"],mode="markers")
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(an)

elif page=="Product Demand Segments":
    product=df.groupby("Sub-Category").agg(Total_Sales=("Sales","sum"),Order_Count=("Order ID","count"),Average_Order_Value=("Sales","mean")).reset_index()
    X=StandardScaler().fit_transform(product[["Total_Sales","Order_Count","Average_Order_Value"]])
    product["Cluster"]=KMeans(n_clusters=4,n_init=10,random_state=42).fit_predict(X)
    comp=PCA(n_components=2).fit_transform(X)
    product["PC1"]=comp[:,0]; product["PC2"]=comp[:,1]
    st.plotly_chart(px.scatter(product,x="PC1",y="PC2",color=product["Cluster"].astype(str),hover_name="Sub-Category"),use_container_width=True)
    st.dataframe(product)
